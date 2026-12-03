# AGENT.md

## Project Context

This repository contains a custom bioinformatics pipeline that uses WisecondorX as one of its components.

The goal is to integrate WisecondorX into the pipeline while making a limited number of targeted modifications to its original implementation.

The original WisecondorX functionality should be preserved unless a specific modification is explicitly requested.

## Main Objectives

1. Integrate WisecondorX source code into this repository.
2. Preserve the original WisecondorX algorithm and behavior wherever possible.
3. Modify only the specific functions or modules required by the project.
4. Ensure compatibility with the existing pipeline.
5. Keep the implementation reproducible and maintainable.

## Repository Organization

Use the following structure when appropriate:

```text
project/
├── pipeline/
│   ├── preprocessing.py
│   ├── analysis.py
│   └── postprocessing.py
│
├── external/
│   └── wisecondorx/
│       ├── original source files
│       └── ...
│
├── config/
├── tests/
├── requirements.txt
├── main.py
├── README.md
└── AGENT.md
```

The WisecondorX source code should be located in `external/wisecondorx/`.

## Rules for Modifying WisecondorX

- Do not rewrite the entire WisecondorX implementation.
- Do not refactor unrelated code.
- Do not change the original algorithm unless explicitly requested.
- Keep modifications as small and localized as possible.
- Preserve original function interfaces unless changing them is necessary.
- Avoid introducing unnecessary dependencies.
- Do not silently remove existing functionality.
- Do not modify original source files outside the scope of the requested task.
- Clearly document every meaningful modification.

## Understanding Before Modifying

Before making changes:

1. Inspect the repository structure.
2. Identify the WisecondorX version and original Git commit, if available.
3. Read the relevant source files.
4. Understand how the affected functions interact with the rest of WisecondorX.
5. Trace how WisecondorX is called from the main pipeline.
6. Identify potential compatibility issues.

Do not start modifying code before understanding the relevant execution flow.

## Integration Requirements

- WisecondorX should be callable from the main pipeline.
- Avoid unnecessary intermediate files and redundant processing.
- Preserve existing CLI functionality whenever possible.
- Make input and output formats explicit.
- Ensure that paths and configuration parameters are handled consistently.
- Keep the integration compatible with the existing environment.

## Testing

After every modification:

1. Run relevant existing tests.
2. Add tests for newly introduced behavior.
3. Verify that original functionality remains intact.
4. Test edge cases where applicable.
5. Check that the modified implementation works within the complete pipeline.

When possible, compare the modified implementation against the original WisecondorX implementation using identical input data.

Do not claim that a modification works without actually testing it.

## Documentation

For every modification, document:

- Which file was modified.
- Which function or class was changed.
- What the original behavior was.
- What the new behavior is.
- Why the modification was necessary.

Preserve the original WisecondorX license and copyright notices.

Do not assume that copying or redistributing source code is permitted without checking its license.

## Git Workflow

- Keep all changes under version control.
- Use descriptive commit messages.
- Avoid mixing unrelated modifications in one commit.
- Preserve the original WisecondorX version or commit reference.
- Make it possible to identify custom modifications separately from upstream code.

## Agent Behavior

When implementing a requested change:

1. First explain which files need modification.
2. Explain the proposed implementation briefly.
3. Make only the necessary changes.
4. Run relevant tests.
5. Report all modified files.
6. Describe any remaining limitations or potential side effects.

If the requested change could affect the core WisecondorX algorithm, explain the implications before implementing it.

If requirements are ambiguous, ask for clarification instead of making assumptions.

## Priority

The priorities, in order, are:

1. Scientific correctness.
2. Preservation of original WisecondorX behavior.
3. Compatibility with the existing pipeline.
4. Reproducibility.
5. Minimal and maintainable modifications.

**General principle: Treat WisecondorX as an established external scientific tool. Modify only what is necessary to achieve the project's objectives, without unnecessarily changing its original implementation.**
