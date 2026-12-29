# Contributing to SheetSage

Thank you for considering a contribution. By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` only when running the live application. Tests should not require API credentials.

## Making changes

1. Create a focused branch from `main`.
2. Keep changes small and documented.
3. Add or update tests for behavior changes.
4. Run the checks below.

```bash
python -m unittest discover -v
python -m compileall -q sheet_sage.py tests
```

## Pull requests

- Explain the problem and the proposed solution.
- Include test evidence.
- Do not include API keys, credentials, local environment files, or private data.
- Update documentation when user-facing behavior changes.
