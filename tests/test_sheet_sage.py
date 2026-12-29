import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import sheet_sage


class ApiKeyTests(unittest.TestCase):
    def test_get_api_key_prefers_openrouter_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "OPENAI_API_KEY=openai-value\n"
                "OPENAI_ROUTER_KEY=openrouter-value\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    sheet_sage.get_api_key(Path(temp_dir)),
                    "openrouter-value",
                )

    def test_get_api_key_falls_back_to_openai_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text("OPENAI_API_KEY=openai-value\n", encoding="utf-8")

            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    sheet_sage.get_api_key(Path(temp_dir)),
                    "openai-value",
                )

    def test_get_api_key_raises_when_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "No API key found"):
                    sheet_sage.get_api_key(Path(temp_dir))


class BaseUrlTests(unittest.TestCase):
    def test_openai_key_ignores_openrouter_base_url(self):
        env = {
            "OPENAI_API_KEY": "openai-value",
            "OPENAI_BASE_URL": sheet_sage.OPENROUTER_API_URL,
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(sheet_sage.get_base_url(), sheet_sage.OPENAI_API_URL)

    def test_openrouter_key_uses_default_url(self):
        with patch.dict(os.environ, {"OPENAI_ROUTER_KEY": "value"}, clear=True):
            self.assertEqual(sheet_sage.get_base_url(), sheet_sage.OPENROUTER_API_URL)

    def test_openrouter_key_honors_custom_url(self):
        env = {"OPENAI_ROUTER_KEY": "value", "OPENAI_BASE_URL": "https://example.test/v1"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(sheet_sage.get_base_url(), "https://example.test/v1")


class TableTests(unittest.TestCase):
    def test_sample_data_loads(self):
        tables = sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR)
        self.assertEqual(
            list(tables), ["app_plans.csv", "library_policies.csv", "store_faqs.csv"]
        )
        for name, table in tables.items():
            self.assertFalse(table.empty, msg=name)
            self.assertFalse(table.isna().any().any(), msg=name)

    def test_folder_without_csv_files_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(FileNotFoundError, "No CSV files"):
                sheet_sage.load_tables(Path(temp_dir))


class AgentTests(unittest.TestCase):
    def test_build_agent_with_sample_data(self):
        tables = sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value"}, clear=True):
            with patch("sheet_sage.load_dotenv"):
                self.assertIsNotNone(sheet_sage.build_agent(tables))

    def test_prompt_describes_tables(self):
        prompt = sheet_sage.build_prompt({"plans.csv": pd.DataFrame({"Price": [9]})})
        self.assertIn('Table "plans" (1 rows)', prompt)
        self.assertIn('Columns: "Price"', prompt)
        self.assertIn(sheet_sage.NOT_FOUND, prompt)

    def test_agent_runs_query_and_returns_answer(self):
        tool_choices = []

        class FakeModel(GenericFakeChatModel):
            def bind_tools(self, tools, tool_choice=None, **kwargs):
                tool_choices.append(tool_choice)
                return self

        call = {
            "name": "query_tables",
            "args": {"query": 'SELECT "Price" FROM "plans"'},
            "id": "call-1",
        }
        model = FakeModel(
            messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage("It costs 9.")])
        )
        tables = {"plans.csv": pd.DataFrame({"Price": [9]})}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value"}, clear=True):
            with patch("sheet_sage.load_dotenv"), patch(
                "sheet_sage.ChatOpenAI", return_value=model
            ), patch("sheet_sage.run_query", wraps=sheet_sage.run_query) as run_query:
                agent = sheet_sage.build_agent(tables)
                self.assertEqual(sheet_sage.ask(agent, "Price?"), "It costs 9.")
        run_query.assert_called_once()
        # The first reply must be a query; after that the model may answer.
        self.assertEqual(tool_choices, ["any", None])


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.connection = sheet_sage.open_database(
            {"my plans.csv": pd.DataFrame({"Name": ["Seed", "Grove"], "Price": [0, 9]})}
        )
        self.addCleanup(self.connection.close)

    def query(self, sql):
        return sheet_sage.run_query(self.connection, sql)

    def test_select_returns_header_and_rows(self):
        result = self.query('SELECT "Name", "Price" * 12 AS yearly FROM "my plans" WHERE "Name" LIKE \'gro%\'')
        self.assertEqual(result, "('Name', 'yearly')\n('Grove', 108)")

    def test_no_rows(self):
        self.assertEqual(self.query('SELECT * FROM "my plans" WHERE "Price" > 99'), sheet_sage.NO_ROWS)

    def test_writes_and_file_access_are_denied(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "other.db"
            for sql in (
                'DELETE FROM "my plans"',
                'DROP TABLE "my plans"',
                'UPDATE "my plans" SET "Price" = 1',
                "CREATE TABLE other (a)",
                f"ATTACH DATABASE '{target}' AS other",
                f"VACUUM INTO '{target}'",
                "PRAGMA writable_schema = 1",
                "SELECT load_extension('x')",
                "SELECT 1; SELECT 2",
            ):
                with self.subTest(sql=sql):
                    self.assertIn("Query failed", self.query(sql))
            self.assertFalse(target.exists())
        self.assertIn("(2,)", self.query('SELECT COUNT(*) FROM "my plans"'))

    def test_large_results_are_cut(self):
        counting = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100) SELECT i FROM n"
        result = self.query(counting)
        self.assertIn(f"Only the first {sheet_sage.MAX_ROWS} rows", result)
        self.assertNotIn("(51,)", result)

    def test_endless_query_is_stopped(self):
        endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
        with patch("sheet_sage.QUERY_TIMEOUT_SECONDS", 0.1):
            self.assertIn("Query failed", self.query(endless))


if __name__ == "__main__":
    unittest.main()
