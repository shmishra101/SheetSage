# Security Policy

## Supported versions

Security fixes are made on the `main` branch only.

## How model output is limited

The language model writes SQL, not Python. SheetSage runs it on an in-memory SQLite copy of your CSV files and allows only reads. Changing data, opening other database files, and loading extensions are blocked, long-running queries are stopped, and the size of each result is limited. Your original CSV files are never modified.

## Known risks

- Questions, column names, and table contents are sent to the configured model provider, unless you use a local model on your own machine. Do not use confidential data unless your agreement with that provider allows it.
- Text inside a CSV file can mislead the model into giving a wrong answer. Use files you trust and check important answers.
- SheetSage has no user accounts or access control. Anyone who can use a running copy can read all the loaded files.

## Reporting a vulnerability

Do not open a public issue. Use **Report a vulnerability** on the repository's [Security tab](https://github.com/shmishra101/SheetSage/security). Include the steps to reproduce the problem and its impact.
