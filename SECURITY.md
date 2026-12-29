# Security Policy

## Supported versions

Security fixes are made on the `main` branch only.

## Known risk: model-generated code

SheetSage uses LangChain's pandas dataframe agent with `allow_dangerous_code=True`. The language model writes Python code, which runs on your machine with your user permissions and no sandbox. A malicious question or CSV file could cause harmful code to run.

- Use only questions and CSV files you trust.
- Run SheetSage in a container or virtual machine when that is not possible.
- Do not expose it as a public or shared service.

Questions and dataset contents are also sent to the configured model provider. Do not use confidential data unless your agreement with that provider allows it.

## Reporting a vulnerability

Do not open a public issue. Use **Report a vulnerability** on the repository's [Security tab](https://github.com/shmishra101/SheetSage/security). Include the steps to reproduce the problem and its impact.
