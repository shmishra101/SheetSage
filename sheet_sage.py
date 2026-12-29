"""Ask natural-language questions about a folder of CSV files."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data"

MODEL = "gpt-4o-mini"
OPENAI_API_URL = "https://api.openai.com/v1"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1"

NOT_FOUND = "I could not find that in the loaded files."


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read every CSV in data_dir, keyed by file name."""
    tables = {path.name: pd.read_csv(path) for path in sorted(data_dir.glob("*.csv"))}
    if not tables:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    return tables


def get_api_key(base_dir: Path) -> str:
    """Load local environment files and return the configured provider key."""
    load_dotenv(base_dir / ".envrc")
    load_dotenv(base_dir / ".env")

    api_key = os.getenv("OPENAI_ROUTER_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "No API key found. Set OPENAI_ROUTER_KEY or OPENAI_API_KEY in your environment or .env file."
        )
    return api_key


def get_base_url() -> str:
    """Return the API endpoint matching the key chosen by get_api_key.

    The OpenAI endpoint is explicit because the OpenAI client would otherwise
    pick up OPENAI_BASE_URL and send an OpenAI key to OpenRouter.
    """
    if os.getenv("OPENAI_ROUTER_KEY"):
        return os.getenv("OPENAI_BASE_URL") or OPENROUTER_API_URL
    return OPENAI_API_URL


def build_prompt(table_names: list[str], question: str) -> str:
    """Combine the question with the rules and the list of loaded tables."""
    listing = "\n".join(f"df{i}: {name}" for i, name in enumerate(table_names, start=1))
    return (
        "Answer the question using only the tables below, looking up values "
        "in the dataframes instead of relying on outside knowledge.\n"
        f"{listing}\n\n"
        f'If the tables do not contain the answer, reply exactly: "{NOT_FOUND}"\n'
        "Keep the reply short and conversational.\n\n"
        f"Question: {question}"
    )


def build_agent(tables: dict[str, pd.DataFrame], verbose: bool = False):
    """Create the dataframe agent for the loaded tables."""
    llm = ChatOpenAI(
        api_key=get_api_key(PROJECT_DIR),
        base_url=get_base_url(),
        model=MODEL,
        temperature=0,
    )
    # The agent runs model-generated Python locally. See SECURITY.md.
    return create_pandas_dataframe_agent(
        llm,
        list(tables.values()),
        agent_type="tool-calling",
        allow_dangerous_code=True,
        verbose=verbose,
    )


def chat(agent, table_names: list[str]) -> None:
    """Answer questions until the user quits."""
    print(f"Loaded: {', '.join(table_names)}")
    print("Ask a question, or type 'exit' to stop.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit", "q"}:
            return
        if not question:
            continue
        try:
            print(agent.invoke(build_prompt(table_names, question))["output"])
        except Exception as exc:  # Keep the session alive after a failed request.
            print(f"Request failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="folder of CSV files (default: the bundled sample data)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show the agent's steps"
    )
    args = parser.parse_args()

    try:
        tables = load_tables(args.data_dir)
        agent = build_agent(tables, verbose=args.verbose)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    chat(agent, list(tables))


if __name__ == "__main__":
    main()
