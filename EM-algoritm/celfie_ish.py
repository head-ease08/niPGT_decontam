from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class ThreeComponentCelFiEISH:
    """
    Трёхкомпонентный (fetal / maternal / unknown) поридовый EM-алгоритм
    с адаптацией атласа ReAtlas и регионально-регуляризованной оценкой профиля примеси.

    Ключевые гарантии:
    1. Совместный критерий остановки по alpha и beta: max(max|Δalpha|, max|Δbeta|) < tol.
    2. Финальный E-шаг выполняется строго ПОСЛЕ последнего M-шага.
    3. Отбор лучшего рестарта выполняется по полной MAP лог-апостериорной целевой функции.
    4. Риды с len(cids) < min_cpg строго исключаются из оценки alpha и beta (is_valid_em = 0, NaN).
    5. Некорректная заглушка OfficialCelFiEISHBaseline удалена; требования PAT/wgbstools/Tabix
       задокументированы отдельно для будущей интеграции с methylgrammarlab/deconvolution_models.
    """

    def __init__(
        self,
        n_components: int = 3,
        max_iter: int = 200,
        tol: float = 1e-6,
        min_cpg: int = 1,
        reatlas_mode: str = "counts_scaled",
        reatlas_cap: float = 20.0,
        unknown_beta_mode: str = "region",
        unknown_prior_strength: float = 16.0,
        unknown_prior_mean: float = 0.5,
        alpha_dirichlet: float = 1e-3,
        post_clip_prob: float = 0.0,
        n_restarts: int = 5,
        seed: int = 42,
    ):
        if n_components not in (2, 3):
            raise ValueError("n_components должен быть равен 2 или 3.")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.min_cpg = min_cpg
        self.reatlas_mode = reatlas_mode
        self.reatlas_cap = reatlas_cap
        self.unknown_beta_mode = unknown_beta_mode
        self.unknown_prior_strength = unknown_prior_strength
        self.unknown_prior_mean = unknown_prior_mean
        self.alpha_dirichlet = alpha_dirichlet
        self.post_clip_prob = post_clip_prob
        self.n_restarts = n_restarts
        self.seed = seed

        self.alpha_: Optional[np.ndarray] = None
        self.alpha_clipped_: Optional[np.ndarray] = None
        self.beta_fitted_: Optional[np.ndarray] = None
        self.log_likelihood_: Optional[float] = None
        self.map_objective_: Optional[float] = None
        self.n_iter_: int = 0
        self.n_valid_reads_: int = 0
        self.n_excluded_reads_: int = 0

    @staticmethod
    def _parse_reads(
        epiread_df: pd.DataFrame,
        min_cpg: int,
        cpg_id_to_idx: Optional[Dict[int, int]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        reads_cpg: List[np.ndarray] = []
        reads_bits: List[np.ndarray] = []
        valid_idx: List[int] = []

        for idx, (s_cpg, s_pat) in enumerate(zip(epiread_df["cpg_ids"], epiread_df["pattern"])):
            s_cpg_str = "" if pd.isna(s_cpg) else str(s_cpg).strip()
            s_pat_str = "" if pd.isna(s_pat) else str(s_pat).strip()
            if not s_cpg_str or not s_pat_str:
                cids = np.array([], dtype=int)
                bits = np.array([], dtype=float)
            else:
                raw_cids = np.fromstring(s_cpg_str, sep=",", dtype=int)
                raw_bits = np.array(
                    [1.0 if ch in ("1", "C", "c") else 0.0 for ch in s_pat_str], dtype=float
                )
                if len(raw_cids) != len(raw_bits):
                    cids = np.array([], dtype=int)
                    bits = np.array([], dtype=float)
                elif cpg_id_to_idx is not None:
                    mapped = [
                        (cpg_id_to_idx[int(c)], b)
                        for c, b in zip(raw_cids, raw_bits)
                        if int(c) in cpg_id_to_idx
                    ]
                    cids = np.array([m[0] for m in mapped], dtype=int)
                    bits = np.array([m[1] for m in mapped], dtype=float)
                else:
                    cids, bits = raw_cids, raw_bits

            reads_cpg.append(cids)
            reads_bits.append(bits)
            if len(cids) >= min_cpg and len(cids) == len(bits):
                valid_idx.append(idx)

        return reads_cpg, reads_bits, np.array(valid_idx, dtype=int)

    def _prepare_reference_counts(
        self, atlas_df: pd.DataFrame, beta0_known: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.reatlas_mode == "none" or self.reatlas_cap <= 0.0:
            return None, None
        req_cols = {"fetal_meth", "fetal_depth", "maternal_meth", "maternal_depth"}
        if self.reatlas_mode == "counts_scaled" and req_cols.issubset(atlas_df.columns):
            d_raw = np.vstack([
                atlas_df["fetal_depth"].to_numpy(dtype=float),
                atlas_df["maternal_depth"].to_numpy(dtype=float),
            ])
            y_raw = np.vstack([
                atlas_df["fetal_meth"].to_numpy(dtype=float),
                atlas_df["maternal_meth"].to_numpy(dtype=float),
            ])
            scale = np.minimum(1.0, self.reatlas_cap / np.maximum(d_raw, 1.0))
            return y_raw * scale, d_raw * scale
        d_ref = np.full_like(beta0_known, float(self.reatlas_cap))
        y_ref = beta0_known * float(self.reatlas_cap)
        return y_ref, d_ref

    @staticmethod
    def _e_step(
        alpha: np.ndarray,
        beta: np.ndarray,
        v_ptr: np.ndarray,
        cpg_flat: np.ndarray,
        bit_flat: np.ndarray,
        n_valid: int,
        k_comp: int,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        b_safe = np.clip(beta, 1e-6, 1.0 - 1e-6)
        log_b = np.log(b_safe)
        log_1mb = np.log(1.0 - b_safe)
        contrib = (
            bit_flat[:, None] * log_b[:, cpg_flat].T
            + (1.0 - bit_flat[:, None]) * log_1mb[:, cpg_flat].T
        )
        log_lik = np.zeros((n_valid, k_comp), dtype=float)
        np.add.at(log_lik, v_ptr, contrib)

        log_joint = log_lik + np.log(np.clip(alpha, 1e-8, 1.0))
        max_lj = np.max(log_joint, axis=1, keepdims=True)
        log_norm = max_lj + np.log(np.sum(np.exp(log_joint - max_lj), axis=1, keepdims=True))
        gamma_v = np.exp(log_joint - log_norm)
        return log_lik, gamma_v, float(np.sum(log_norm))

    def _log_prior(
        self,
        alpha: np.ndarray,
        beta: np.ndarray,
        y_ref: Optional[np.ndarray],
        d_ref: Optional[np.ndarray],
        a_u: float,
        b_u: float,
        first_reg_idx: np.ndarray,
    ) -> float:
        lp = float(self.alpha_dirichlet * np.sum(np.log(np.clip(alpha, 1e-12, 1.0))))
        bs = np.clip(beta, 1e-6, 1.0 - 1e-6)
        if y_ref is not None and d_ref is not None:
            lp += float(np.sum((y_ref + 0.5) * np.log(bs[:2]) + (d_ref - y_ref + 0.5) * np.log(1.0 - bs[:2])))
        if self.n_components == 3:
            if self.unknown_beta_mode == "region":
                ru = bs[2, first_reg_idx]
                lp += float(np.sum(a_u * np.log(ru) + b_u * np.log(1.0 - ru)))
            elif self.unknown_beta_mode == "cpg":
                lp += float(np.sum(a_u * np.log(bs[2]) + b_u * np.log(1.0 - bs[2])))
        return lp

    def fit_transform_reads(self, epiread_df: pd.DataFrame, atlas_df: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        atlas_reset = atlas_df.reset_index(drop=True)
        n_reads = len(epiread_df)
        n_cpg_total = len(atlas_reset)
        K = self.n_components

        cpg_id_to_idx: Optional[Dict[int, int]] = None
        if "cpg_id" in atlas_reset.columns:
            cpg_id_to_idx = {int(cid): i for i, cid in enumerate(atlas_reset["cpg_id"])}

        beta0_known = np.vstack([
            np.clip(atlas_reset["fetal_beta"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4),
            np.clip(atlas_reset["maternal_beta"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4),
        ])
        y_ref, d_ref = self._prepare_reference_counts(atlas_reset, beta0_known)

        if "reg_id" in atlas_reset.columns:
            cpg_to_reg = pd.Categorical(atlas_reset["reg_id"]).codes.astype(int)
        elif "region_id" in atlas_reset.columns:
            cpg_to_reg = pd.Categorical(atlas_reset["region_id"]).codes.astype(int)
        else:
            cpg_to_reg = np.arange(n_cpg_total, dtype=int)
        n_reg = int(cpg_to_reg.max()) + 1
        _, first_reg_idx = np.unique(cpg_to_reg, return_index=True)

        reads_cpg, reads_bits, valid_idx = self._parse_reads(epiread_df, self.min_cpg, cpg_id_to_idx)
        n_valid = len(valid_idx)
        self.n_valid_reads_ = n_valid
        self.n_excluded_reads_ = n_reads - n_valid

        if n_valid == 0:
            raise ValueError(f"Нет ни одного валидного рида с числом CpG >= {self.min_cpg}.")

        v_read_ptr: List[int] = []
        cpg_flat_list: List[int] = []
        bit_flat_list: List[float] = []
        for vi, r_idx in enumerate(valid_idx):
            cids = reads_cpg[r_idx]
            bits = reads_bits[r_idx]
            v_read_ptr.extend([vi] * len(cids))
            cpg_flat_list.extend(cids.tolist())
            bit_flat_list.extend(bits.tolist())

        v_ptr = np.array(v_read_ptr, dtype=int)
        cpg_flat = np.array(cpg_flat_list, dtype=int)
        bit_flat = np.array(bit_flat_list, dtype=float)
        reg_flat = cpg_to_reg[cpg_flat]

        a_u_prior = self.unknown_prior_strength * self.unknown_prior_mean
        b_u_prior = self.unknown_prior_strength * (1.0 - self.unknown_prior_mean)

        best_map_obj = -np.inf
        best_state = None

        for restart in range(self.n_restarts):
            if K == 2:
                alpha = np.array([0.20, 0.80]) if restart == 0 else rng.dirichlet([2.0, 5.0])
                beta = beta0_known.copy()
            else:
                alpha = np.array([0.20, 0.70, 0.10]) if restart == 0 else rng.dirichlet([2.0, 5.0, 1.5])
                if self.unknown_beta_mode == "fixed":
                    beta_u = np.full(n_cpg_total, self.unknown_prior_mean, dtype=float)
                elif self.unknown_beta_mode == "region":
                    reg_u = (
                        np.full(n_reg, self.unknown_prior_mean, dtype=float)
                        if restart == 0
                        else rng.beta(2.0, 2.0, size=n_reg)
                    )
                    beta_u = reg_u[cpg_to_reg]
                else:
                    beta_u = (
                        np.full(n_cpg_total, self.unknown_prior_mean, dtype=float)
                        if restart == 0
                        else rng.beta(2.0, 2.0, size=n_cpg_total)
                    )
                beta = np.vstack([beta0_known.copy(), beta_u])

            iters_used = 0
            for it in range(1, self.max_iter + 1):
                iters_used = it
                # 1. E-шаг на текущих (alpha, beta)
                _, gamma_v, _ = self._e_step(alpha, beta, v_ptr, cpg_flat, bit_flat, n_valid, K)

                # 2. Сохраняем ОБА состояния до M-шага
                alpha_prev = alpha.copy()
                beta_prev = beta.copy()

                # 3. M-шаг для alpha строго по валидным ридам
                alpha = (np.sum(gamma_v, axis=0) + self.alpha_dirichlet) / (
                    n_valid + K * self.alpha_dirichlet
                )

                # 4. M-шаг для beta (ReAtlas + регуляризованный unknown)
                g_flat = gamma_v[v_ptr]
                if y_ref is not None and d_ref is not None:
                    num_k = np.zeros((2, n_cpg_total), dtype=float)
                    den_k = np.zeros((2, n_cpg_total), dtype=float)
                    for t in (0, 1):
                        np.add.at(num_k[t], cpg_flat, g_flat[:, t] * bit_flat)
                        np.add.at(den_k[t], cpg_flat, g_flat[:, t])
                    beta[:2] = (y_ref + num_k + 0.5) / (d_ref + den_k + 1.0)

                if K == 3 and self.unknown_beta_mode == "region":
                    num_r = np.zeros(n_reg, dtype=float)
                    den_r = np.zeros(n_reg, dtype=float)
                    np.add.at(num_r, reg_flat, g_flat[:, 2] * bit_flat)
                    np.add.at(den_r, reg_flat, g_flat[:, 2])
                    reg_u = (num_r + a_u_prior) / (den_r + a_u_prior + b_u_prior)
                    beta[2] = reg_u[cpg_to_reg]
                elif K == 3 and self.unknown_beta_mode == "cpg":
                    num_u = np.zeros(n_cpg_total, dtype=float)
                    den_u = np.zeros(n_cpg_total, dtype=float)
                    np.add.at(num_u, cpg_flat, g_flat[:, 2] * bit_flat)
                    np.add.at(den_u, cpg_flat, g_flat[:, 2])
                    beta[2] = (num_u + a_u_prior) / (den_u + a_u_prior + b_u_prior)

                # 5. Совместный критерий остановки по alpha и beta
                alpha_diff = float(np.max(np.abs(alpha - alpha_prev)))
                beta_diff = float(np.max(np.abs(beta - beta_prev)))
                if max(alpha_diff, beta_diff) < self.tol:
                    break

            # 6. Финальный E-шаг строго ПОСЛЕ последнего M-шага
            final_ll_v, final_gamma_v, final_tot_ll = self._e_step(
                alpha, beta, v_ptr, cpg_flat, bit_flat, n_valid, K
            )
            final_map_obj = final_tot_ll + self._log_prior(
                alpha, beta, y_ref, d_ref, a_u_prior, b_u_prior, first_reg_idx
            )
            if final_map_obj > best_map_obj:
                best_map_obj = final_map_obj
                best_state = (
                    alpha.copy(),
                    beta.copy(),
                    final_gamma_v.copy(),
                    final_ll_v.copy(),
                    final_tot_ll,
                    final_map_obj,
                    iters_used,
                )

        alpha, beta, gamma_v, final_ll_v, tot_ll, map_obj, iters_used = best_state
        self.alpha_ = alpha
        self.beta_fitted_ = beta
        self.log_likelihood_ = tot_ll
        self.map_objective_ = map_obj
        self.n_iter_ = iters_used

        if self.post_clip_prob > 0.0:
            gc = np.where(gamma_v < self.post_clip_prob, 0.0, gamma_v)
            rs = gc.sum(axis=1, keepdims=True)
            gc = np.where(rs > 0.0, gc / np.maximum(rs, 1e-12), gamma_v)
            self.alpha_clipped_ = np.mean(gc, axis=0)
        else:
            self.alpha_clipped_ = alpha.copy()

        known_alpha = alpha[:2] / np.maximum(alpha[:2].sum(), 1e-12)
        known_joint = final_ll_v[:, :2] + np.log(np.clip(known_alpha, 1e-8, 1.0))
        max_kj = np.max(known_joint, axis=1, keepdims=True)
        known_marg_v = (
            max_kj + np.log(np.sum(np.exp(known_joint - max_kj), axis=1, keepdims=True))
        ).ravel()

        # новый стек

        valid_lookup: Dict[int, int] = {int(idx): vi for vi, idx in enumerate(valid_idx)}
        has_bam_idx = "bam_idx" in epiread_df.columns
        coord_cols = [c for c in ("chrom", "start", "end", "flag") if c in epiread_df.columns]
        has_sample_id = "sample_id" in epiread_df.columns
        rows = []

        for r in range(n_reads):
            cids = reads_cpg[r]
            bits = reads_bits[r]
            n_c = len(cids)
            disc = float(np.mean(np.abs(np.diff(bits)))) if n_c > 1 else 0.0
            delta_b = float(np.mean(np.abs(beta[1, cids] - beta[0, cids]))) if n_c > 0 else 0.0

            rec = {}
            if has_bam_idx:
                rec["bam_idx"] = int(epiread_df["bam_idx"].iloc[r])
            rec["read_id"] = epiread_df["read_id"].iloc[r]
            for col in coord_cols:
                rec[col] = epiread_df[col].iloc[r]
            rec.update(
                {
                    "is_valid_em": 1 if r in valid_lookup else 0,
                    "n_cpg": n_c,
                    "frag_len": float(epiread_df["frag_len"].iloc[r]),
                    "discordance": disc,
                    "delta_beta": delta_b,
                }
            )
            if has_sample_id:
                rec["sample_id"] = epiread_df["sample_id"].iloc[r]

            if r in valid_lookup:
                vi = valid_lookup[r]
                p_f = float(np.clip(gamma_v[vi, 0], 1e-6, 1.0 - 1e-6))
                p_m = float(np.clip(gamma_v[vi, 1], 1e-6, 1.0 - 1e-6))
                p_u = float(np.clip(gamma_v[vi, 2], 1e-6, 1.0 - 1e-6)) if K == 3 else 0.0
                rec["p_fetal_em"] = p_f
                rec["p_maternal_em"] = p_m
                rec["p_unknown_em"] = p_u
                rec["logit_em"] = float(np.log(p_f / (1.0 - p_f)))
                rec["norm_loglik"] = float(known_marg_v[vi] / max(n_c, 1))
                rec["llr_unknown"] = (
                    float((final_ll_v[vi, 2] - np.max(final_ll_v[vi, :2])) / max(n_c, 1))
                    if K == 3
                    else 0.0
                )
            else:
                rec["p_fetal_em"] = np.nan
                rec["p_maternal_em"] = np.nan
                rec["p_unknown_em"] = np.nan
                rec["logit_em"] = np.nan
                rec["norm_loglik"] = np.nan
                rec["llr_unknown"] = np.nan

            rows.append(rec)

        return pd.DataFrame(rows)