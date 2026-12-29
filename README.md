# SheetSage

[![Python CI](https://github.com/shmishra101/SheetSage/actions/workflows/python-ci.yml/badge.svg)](https://github.com/shmishra101/SheetSage/actions/workflows/python-ci.yml)

SheetSage is a command-line assistant that answers plain-English questions about your CSV files, using LangChain and OpenAI-compatible models.

> [!WARNING]
> SheetSage runs Python code written by the language model on your machine, without a sandbox. Use only CSV files you trust, and use a container or virtual machine for anything else. See [SECURITY.md](SECURITY.md).

## Features

- Loads every CSV file in a folder and answers questions across them
- Works with OpenAI or OpenRouter
- Is instructed to say so when the answer is not in your files
- Includes small, fictional sample datasets to try

## Requirements

- Python 3.11 or newer (check with `python3 --version`)
- An OpenAI API key or OpenRouter API key

## Quick start

```bash
git clone https://github.com/shmishra101/SheetSage.git
cd SheetSage

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Uncomment and set one provider key in `.env`:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Use OpenAI directly |
| `OPENAI_ROUTER_KEY` | Use OpenRouter; takes priority if both keys are set |
| `OPENAI_BASE_URL` | Optional custom endpoint, used only with `OPENAI_ROUTER_KEY` |

Questions and dataset contents are sent to the provider you choose, which may charge for usage.

Do not commit `.env` or real API keys.

Start the assistant with the sample data:

```bash
python sheet_sage.py
```

Or point it at your own folder of CSV files:

```bash
python sheet_sage.py path/to/folder
```

Add `--verbose` to see the agent's steps.

Questions to try with the sample data:

- `How much does a backpack repair cost?`
- `When is the library open on Saturday?`
- `How much storage does the Grove plan include?`

Enter `exit`, `quit`, or `q` to stop.

To see example answers without running anything, open the [demo notebook](examples/demo.ipynb). To run it yourself, also install Jupyter with `pip install notebook`.

## How it works

The app, the LangChain agent and the dataframes run on your computer. The language model runs on the provider's servers, and the agent calls it over the internet. The CSV files themselves are not uploaded, but the first rows of each table and the results of the model's code are sent to the model. For a small table, that can be all of its rows.

```mermaid
flowchart TB
    user([You])

    subgraph local["Your computer"]
        cli["sheet_sage.py<br/>command-line chat"]
        agent["LangChain dataframe agent<br/>manages the conversation with the model"]
        tool["Python tool<br/>runs the model's code, no sandbox"]
        df[("pandas dataframes<br/>in memory")]
        csv[/"CSV files"/]
    end

    subgraph remote["Model provider: OpenAI or OpenRouter"]
        llm["Language model<br/>gpt-4o-mini"]
    end

    csv -->|"loaded at startup"| df
    user <-->|"question / answer"| cli
    cli <--> agent
    agent -->|"question, first rows, code results"| llm
    llm -->|"Python code or final answer"| agent
    agent <-->|"code / result"| tool
    tool <--> df
```

1. At startup, SheetSage loads each CSV into a pandas dataframe.
2. The agent sends your question to the model, along with the file names and the first five rows of each table.
3. If it needs more data, the model replies with Python code. It cannot reach your computer, so it can only ask the agent to run it.
4. The agent runs the code on your computer and sends the result back to the model.
5. Steps 3 and 4 repeat if needed. The model then replies with the answer, which SheetSage prints.

## Project structure

```text
SheetSage/
├── .github/              # CI workflow, issue and pull request templates
├── data/                 # Fictional sample datasets
├── examples/             # Demo notebook
├── tests/                # Unit tests (no API key needed)
├── sheet_sage.py         # Command-line application
├── requirements.txt
├── .env.example
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── SECURITY.md
├── LICENSE
└── README.md
```

## Limitations

- Each question is independent. Earlier questions are not remembered.
- Answers can be wrong. Check important ones against the CSV files.
- The agent depends on `langchain-experimental`, which is no longer actively maintained.

## Testing

Run the test suite:

```bash
python -m unittest discover -v
```

Run a syntax check:

```bash
python -m compileall -q sheet_sage.py tests
```

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## Security

Never commit API keys or environment files. See [SECURITY.md](SECURITY.md) for known risks and how to report a vulnerability.

## License

SheetSage is licensed under the [Apache License 2.0](LICENSE).
