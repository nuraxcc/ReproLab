## What and why

<!-- One or two sentences. Link the issue: Fixes #123 -->

## How it was checked

- [ ] `ruff check .` and `ruff format --check .`
- [ ] `mypy src tests` (strict)
- [ ] `pytest`
- [ ] Real run (if the change touches the pipeline): repository + resulting level

## Checklist

- [ ] Authors' source files of checked repositories are never modified (only auxiliary files)
- [ ] Repository code still runs only in Docker, without network at run time, without secrets
- [ ] Numbers are compared in code, not by an LLM
- [ ] Docs updated (README / docs/INSTALL.md / CHANGELOG.md) if behaviour changed
- [ ] No secrets, tokens or personal paths in code, traces or fixtures
