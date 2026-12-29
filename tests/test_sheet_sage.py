import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_prompt_lists_tables_and_question(self):
        prompt = sheet_sage.build_prompt(["a.csv", "b.csv"], "How many?")
        self.assertIn("df1: a.csv\ndf2: b.csv", prompt)
        self.assertIn("How many?", prompt)
        self.assertIn(sheet_sage.NOT_FOUND, prompt)


if __name__ == "__main__":
    unittest.main()
