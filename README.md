# SheetSage

[![Python CI](https://github.com/shmishra101/SheetSage/actions/workflows/python-ci.yml/badge.svg)](https://github.com/shmishra101/SheetSage/actions/workflows/python-ci.yml)

SheetSage is a command-line assistant that answers plain-English questions about your CSV files, using LangChain and OpenAI-compatible models.

> [!NOTE]
> The model can only run read-only SQL on a temporary copy of your CSV files. Your questions and data are still sent to the model provider. See [SECURITY.md](SECURITY.md).

## Features

- Answers questions across any CSV files or folders you give it
- Detects common separators and encodings, including Excel exports
- Lets you choose a bundled prompt or write your own
- Works with OpenAI, OpenRouter, or a model running on your own machine
- Is instructed to say so when the answer is not in your files
- Includes small, fictional sample datasets to try

## Requirements

- Python 3.11 or newer (check with `python3 --version`)
- An OpenAI API key, an OpenRouter API key, or a local model server such as [Ollama](https://ollama.com)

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

Uncomment and set one provider in `.env`:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Use OpenAI directly |
| `OPENAI_ROUTER_KEY` | Use OpenRouter; takes priority if both keys are set |
| `OPENAI_BASE_URL` | Optional custom endpoint, used only with `OPENAI_ROUTER_KEY` |
| `LOCAL_MODEL` | Use this model from a local server; takes priority over both keys |
| `LOCAL_BASE_URL` | Optional local server address; defaults to Ollama at `http://localhost:11434/v1` |
| `LOCAL_API_KEY` | Optional, only if your local server requires a key |

With a cloud provider, questions and dataset contents are sent to that provider, which may charge for usage. With a model server on your own machine, they stay there.

Do not commit `.env` or real API keys.

Start the assistant with the sample data:

```bash
python sheet_sage.py
```

Questions to try with the sample data:

- `How much does a backpack repair cost?`
- `When is the library open on Saturday?`
- `How much storage does the Grove plan include?`

Enter `exit`, `quit`, or `q` to stop. Add `--verbose` to see the SQL queries.

To see example answers without running anything, open the [demo notebook](examples/demo.ipynb). To run it yourself, also install Jupyter with `pip install notebook`.

## Use a local model

With [Ollama](https://ollama.com) installed and running, download a model and pass its name:

```bash
ollama pull qwen2.5:3b
python sheet_sage.py --local-model qwen2.5:3b
```

To make it the default, set `LOCAL_MODEL` in `.env` instead. No API key is needed, and your cloud keys are never sent to the local server.

Other servers with an OpenAI-compatible API, such as LM Studio, llama.cpp and vLLM, work by setting `LOCAL_BASE_URL`, for example `http://localhost:1234/v1`.

The model must support tool calling. Small models are much less accurate than cloud models: they can miss answers that are in your files. Use the largest one your computer can run comfortably, and check it with questions you know the answers to.

## Use your own data and prompt

Pass any mix of CSV files and folders:

```bash
python sheet_sage.py sales.csv path/to/folder
```

Each file needs a header row and a unique name. Comma, semicolon, tab and pipe separators are detected, as are UTF-8, UTF-16 and Windows-1252 encodings. Decimal commas, such as `1.234,50`, are understood in files separated by semicolons or tabs. Excel workbooks must be exported as CSV first.

The prompt sets the assistant's role, tone and rules. Choose a bundled one with `--prompt`:

| Name | Use it for |
| --- | --- |
| `default` | Short, conversational answers |
| `customer_support` | Replies ready to send to a customer |
| `data_analyst` | Calculated results with a short explanation |

```bash
python sheet_sage.py sales.csv --prompt data_analyst
```

To write your own, copy a file from [prompts/](prompts/), edit it, and pass its path:

```bash
cp prompts/default.txt my_prompt.txt
python sheet_sage.py sales.csv --prompt my_prompt.txt
```

Your file replaces the bundled prompt completely, so keep the rules about using only the tables unless you want to change them. SheetSage adds the table descriptions and SQL guidance for you.

## How it works

The app, the LangChain agent and the database run on your computer. With a cloud provider, the language model runs on the provider's servers, and the agent calls it over the internet. With a local model, it runs on your computer too. The CSV files themselves are not uploaded, but the first rows of each table and the results of each query are sent to the model. For a small table, that can be all of its rows.

```mermaid
flowchart TB
    user([You])

    subgraph local["Your computer"]
        cli["sheet_sage.py<br/>command-line chat"]
        agent["LangChain agent<br/>manages the conversation with the model"]
        tool["query_tables tool<br/>runs read-only SQL"]
        db[("In-memory SQLite<br/>temporary copy")]
        csv[/"CSV files"/]
    end

    subgraph remote["Model server: OpenAI, OpenRouter or local"]
        llm["Language model"]
    end

    csv -->|"loaded at startup"| db
    user <-->|"question / answer"| cli
    cli <--> agent
    agent -->|"question, table descriptions, query results"| llm
    llm -->|"SQL query or final answer"| agent
    agent <-->|"SQL / rows"| tool
    tool <--> db
```

1. At startup, SheetSage copies each CSV into a temporary in-memory SQLite database.
2. The agent sends your question to the model, along with the prompt and each table's name, columns, row count and first two rows.
3. The model replies with a SQL query. It cannot open your files itself, so it can only ask the agent to run it.
4. The agent runs the query locally, read-only, and sends the resulting rows back to the model.
5. Steps 3 and 4 repeat if the model needs more data. It then replies with the answer, which SheetSage prints.

## Project structure

```text
SheetSage/
├── .github/              # CI workflow, issue and pull request templates
├── data/                 # Fictional sample datasets
├── examples/             # Demo notebook
├── prompts/              # Bundled prompts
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
- Each query returns at most 50 rows and about 50,000 characters to the model, and stops after 5 seconds. Very long cells are cut.
- A column is treated as numbers only if every value in it is a plain number. Columns with values such as `$5` or `Unlimited` are text, so check answers that compare or add them.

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
