import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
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
                with self.assertRaisesRegex(ValueError, "No model configured"):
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


class LocalModelTests(unittest.TestCase):
    CLOUD_KEYS = {"OPENAI_API_KEY": "openai-value", "OPENAI_ROUTER_KEY": "openrouter-value"}

    def test_local_model_takes_priority_and_hides_cloud_keys(self):
        env = {**self.CLOUD_KEYS, "LOCAL_MODEL": "llama"}
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(sheet_sage.get_api_key(Path(temp_dir)), "not-needed")
                self.assertEqual(sheet_sage.get_base_url(), sheet_sage.LOCAL_API_URL)
                self.assertEqual(sheet_sage.get_model(), "llama")

    def test_local_server_settings(self):
        env = {
            "LOCAL_MODEL": "llama",
            "LOCAL_BASE_URL": "http://localhost:1234/v1",
            "LOCAL_API_KEY": "local-value",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(sheet_sage.get_api_key(Path(temp_dir)), "local-value")
                self.assertEqual(sheet_sage.get_base_url(), "http://localhost:1234/v1")

    def test_cloud_model_is_the_default(self):
        with patch.dict(os.environ, self.CLOUD_KEYS, clear=True):
            self.assertEqual(sheet_sage.get_model(), sheet_sage.MODEL)

    def test_agent_calls_only_the_local_server(self):
        requests = []
        proxied = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], body["model"]))
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.send_header("x-should-retry", "false")
                self.end_headers()

            def log_message(self, *args):
                pass

        class ProxyHandler(Handler):
            def do_POST(self):
                proxied.append(self.path)
                self.send_error(502)

        server, proxy = (HTTPServer(("127.0.0.1", 0), h) for h in (Handler, ProxyHandler))
        for each in (server, proxy):
            self.addCleanup(each.server_close)
            threading.Thread(target=each.serve_forever, daemon=True).start()
            self.addCleanup(each.shutdown)

        env = {
            **self.CLOUD_KEYS,
            "LOCAL_MODEL": "llama",
            "LOCAL_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "HTTP_PROXY": f"http://127.0.0.1:{proxy.server_port}",
            "http_proxy": f"http://127.0.0.1:{proxy.server_port}",
            "OPENAI_PROXY": f"http://127.0.0.1:{proxy.server_port}",
        }
        tables = sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR)
        with patch.dict(os.environ, env, clear=True), patch("sheet_sage.load_dotenv"):
            agent = sheet_sage.build_agent(tables)
            with self.assertRaises(Exception):
                sheet_sage.ask(agent, "Hello?")
        self.assertEqual(requests[0], ("/v1/chat/completions", "Bearer not-needed", "llama"))
        self.assertEqual(proxied, [])

    def test_empty_local_model_does_not_fall_back_to_the_cloud(self):
        for name in ("", " "):
            with self.subTest(name=name), patch("sys.argv", ["sheet_sage.py", "--local-model", name]):
                with patch("sheet_sage.build_agent") as build_agent, patch("sys.stderr"):
                    with self.assertRaises(SystemExit):
                        sheet_sage.main()
                build_agent.assert_not_called()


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

    def read(self, text, encoding="utf-8"):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "t.csv"
            path.write_text(text, encoding=encoding)
            return sheet_sage.read_csv(path)

    def query(self, text, sql):
        connection = sheet_sage.open_database({"t.csv": self.read(text)})
        self.addCleanup(connection.close)
        return sheet_sage.run_query(connection, sql)

    def test_text_values_are_kept_as_written(self):
        for value in ("02139", "NA", "None", "True", "+4412", "1E5", "12345678901234567890"):
            with self.subTest(value=value):
                result = self.query(f"Code\n{value}\n", f"SELECT * FROM t WHERE Code = '{value}'")
                self.assertEqual(result, f"('Code',)\n('{value}',)")

    def test_plain_numbers_are_converted(self):
        text = "id,price,small\n1,1.50,1.2e-05\n,-2,.5\n9223372036854775807,,3\n"
        self.assertEqual(
            self.query(text, "SELECT * FROM t"),
            "('id', 'price', 'small')\n(1, 1.5, 1.2e-05)\n(None, -2.0, 0.5)\n"
            "(9223372036854775807, None, 3.0)",
        )

    def test_columns_that_differ_only_in_case_are_renamed(self):
        self.assertEqual(list(self.read("Name,name,NAME\n1,2,3\n")), ["Name", "name_2", "NAME_3"])

    def test_files_and_folders_can_be_mixed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            extra = Path(temp_dir) / "EXTRA.CSV"
            extra.write_text("a\n1\n", encoding="utf-8")
            tables = sheet_sage.load_tables(
                sheet_sage.DEFAULT_DATA_DIR / "app_plans.csv", Path(temp_dir)
            )
        self.assertEqual(list(tables), ["app_plans.csv", "EXTRA.CSV"])

    def test_duplicate_names_and_missing_paths_raise(self):
        with self.assertRaisesRegex(ValueError, "Two files"):
            sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR, sheet_sage.DEFAULT_DATA_DIR)
        with tempfile.TemporaryDirectory() as temp_dir:
            clash = Path(temp_dir) / "APP_PLANS.csv"
            clash.write_text("a\n1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Two files"):
                sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR, clash)
        with self.assertRaisesRegex(FileNotFoundError, "No such file"):
            sheet_sage.load_tables(Path("missing.csv"))


class AgentTests(unittest.TestCase):
    def test_build_agent_with_sample_data(self):
        tables = sheet_sage.load_tables(sheet_sage.DEFAULT_DATA_DIR)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value"}, clear=True):
            with patch("sheet_sage.load_dotenv"):
                self.assertIsNotNone(sheet_sage.build_agent(tables))

    def test_prompt_describes_tables(self):
        prompt = sheet_sage.build_prompt(
            {"plans.csv": pd.DataFrame({"Price": [9], "Notes": ["x" * 10_000]})}, "Be brief."
        )
        self.assertIn('Table "plans" (1 rows)', prompt)
        self.assertIn('Columns: "Price" (number), "Notes" (text)', prompt)
        self.assertTrue(prompt.startswith("Be brief."))
        self.assertLess(len(prompt), 3_000)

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

    def test_prompt_and_question_reach_the_model(self):
        instructions = 'Reply as JSON like {"answer": 1}.'
        tables = {"{odd} name.csv": pd.DataFrame({"a": [1]}), "b.csv": pd.DataFrame({"a": [2]})}
        seen = []

        class FakeModel(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

            def _generate(self, messages, *args, **kwargs):
                seen.extend(messages)
                return super()._generate(messages, *args, **kwargs)

        model = FakeModel(messages=iter([AIMessage("Done.")]))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-value"}, clear=True):
            with patch("sheet_sage.load_dotenv"), patch("sheet_sage.ChatOpenAI", return_value=model):
                agent = sheet_sage.build_agent(tables, instructions=instructions)
                self.assertEqual(sheet_sage.ask(agent, "How {many}?"), "Done.")
        self.assertEqual(seen[0].type, "system")
        self.assertIn(instructions, seen[0].content)
        self.assertIn('Table "{odd} name"', seen[0].content)
        self.assertEqual(seen[1].content, "How {many}?")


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

    def test_misspelled_name_is_an_error(self):
        for sql in ('SELECT "Prices" FROM "my plans"', 'SELECT * FROM "my plans" WHERE "Nme" LIKE \'%a%\''):
            with self.subTest(sql=sql):
                self.assertIn("no such column", self.query(sql))

    def test_quotes_in_text_and_comments_are_left_alone(self):
        for sql, expected in {
            """SELECT 'say "hi", it''s' AS a""": """say "hi", it's""",
            'SELECT 1 -- don\'t "stop\n + 1 AS "total ""x"""': "(2,)",
            'SELECT /* it\'s "ok" */ "Price" FROM [my plans] WHERE `Name` = \'Grove\'': "(9,)",
        }.items():
            with self.subTest(sql=sql):
                self.assertIn(expected, self.query(sql).replace("\\'", "'"))

    def test_like_ignores_case_in_every_alphabet(self):
        for sql in (
            "SELECT 'École' LIKE '%éCOLE%'",
            "SELECT 'МОСКВА' LIKE 'москв_'",
            "SELECT '50% Off' LIKE '50!% o%' ESCAPE '!'",
            "SELECT 125 LIKE '12%'",
        ):
            with self.subTest(sql=sql):
                self.assertTrue(self.query(sql).endswith("(1,)"))
        self.assertTrue(self.query("SELECT NULL LIKE 'a'").endswith("(None,)"))

    def test_result_size_is_limited(self):
        counting = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 40) "
        result = self.query(counting + "SELECT hex(zeroblob(400000)) FROM n")
        self.assertIn("[cut, 800000 characters in total]", result)
        self.assertIn("Narrow the query", result)
        self.assertLess(len(result), sheet_sage.MAX_RESULT_CHARS + 1_000)

        wide = ", ".join(["zeroblob(1000000)"] * (sheet_sage.MAX_COLUMNS + 1))
        self.assertIn("Query failed", self.query(f"SELECT {wide}"))

    def test_long_search_pattern_is_rejected(self):
        self.assertIn("Query failed", self.query(f"SELECT 'x' LIKE '{'%x_' * 100}'"))

    def test_endless_query_is_stopped(self):
        endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
        with patch("sheet_sage.QUERY_TIMEOUT_SECONDS", 0.1):
            self.assertIn("Query failed", self.query(endless))


class PromptTests(unittest.TestCase):
    def test_bundled_prompts_load(self):
        for name in ("default", "customer_support", "data_analyst"):
            self.assertTrue(sheet_sage.load_instructions(name))

    def test_custom_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mine.txt"
            path.write_text("Réponds en français.\n", encoding="utf-8")
            self.assertEqual(sheet_sage.load_instructions(str(path)), "Réponds en français.")

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "empty.txt"
            path.write_text(" \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                sheet_sage.load_instructions(str(path))

    def test_file_that_is_not_utf8_is_named_in_the_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mine.txt"
            path.write_text("Réponds en français.", encoding="utf-16")
            with self.assertRaisesRegex(ValueError, "mine.txt.*UTF-8"):
                sheet_sage.load_instructions(str(path))

    def test_command_uses_the_given_files_and_prompt(self):
        seen = []

        class FakeModel(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

            def _generate(self, messages, *args, **kwargs):
                seen.extend(messages)
                return super()._generate(messages, *args, **kwargs)

        model = FakeModel(messages=iter([AIMessage("It costs 1.5.")]))
        with tempfile.TemporaryDirectory() as temp_dir:
            sales = Path(temp_dir) / "sales.csv"
            sales.write_text("name;price\nSeed;1,50\n", encoding="utf-8")
            prompt = Path(temp_dir) / "mine.txt"
            prompt.write_text("Answer like a pirate.", encoding="utf-8")
            argv = ["sheet_sage.py", str(sales), "--prompt", str(prompt)]
            with patch("sys.argv", argv), patch("sheet_sage.load_dotenv"), patch(
                "sheet_sage.ChatOpenAI", return_value=model
            ), patch.dict(os.environ, {"OPENAI_API_KEY": "test-value"}, clear=True), patch(
                "builtins.input", side_effect=["How much is the seed?", "exit"]
            ), patch("builtins.print") as output:
                sheet_sage.main()
        self.assertTrue(seen[0].content.startswith("Answer like a pirate."))
        self.assertIn('Table "sales" (1 rows)', seen[0].content)
        self.assertEqual(seen[1].content, "How much is the seed?")
        output.assert_any_call("It costs 1.5.")

    def test_unknown_name_lists_bundled_prompts(self):
        with self.assertRaisesRegex(FileNotFoundError, "customer_support, data_analyst, default"):
            sheet_sage.load_instructions("missing")


class CsvFormatTests(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "table.csv"
            path.write_bytes(data)
            return sheet_sage.read_csv(path)

    def test_separators_and_encodings(self):
        cases = {
            "comma": "name,price\nCafé,1\n".encode(),
            "semicolon": "name;price\nCafé;1\n".encode(),
            "tab": "name\tprice\nCafé\t1\n".encode(),
            "pipe": "name|price\nCafé|1\n".encode(),
            "excel utf-8": "name,price\r\nCafé,1\r\n".encode("utf-8-sig"),
            "windows": "name;price\r\nCafé;1\r\n".encode("cp1252"),
            "utf-16": "name\tprice\nCafé\t1\n".encode("utf-16"),
            "quoted": 'name,"price"\n"Café",1\n'.encode(),
        }
        for label, data in cases.items():
            with self.subTest(label):
                table = self.read(data)
                self.assertEqual(list(table.columns), ["name", "price"])
                self.assertEqual(table.iloc[0].tolist(), ["Café", 1])

    def rows(self, text):
        table = self.read(text.encode())
        return [list(table.columns), *table.values.tolist()]

    def test_header_that_makes_the_separator_hard_to_find(self):
        cases = {
            '"Price\n(EUR)";name;qty\n5;Seed;2\n': [["Price\n(EUR)", "name", "qty"], [5, "Seed", 2]],
            "Artikel;Preis, netto\nSeed;1,50\n": [["Artikel", "Preis, netto"], ["Seed", 1.5]],
            "\n \r\nname;price\nSeed;1\n": [["name", "price"], ["Seed", 1]],
            "sep=;\r\nname;price\r\nSeed;1\r\n": [["name", "price"], ["Seed", 1]],
            "note\nhello, world\n": [["note"], ["hello, world"]],
            "a,b,c\n1,2,3\n4,5\n6\n": [["a", "b", "c"], [1, 2, 3], [4, 5, None], [6, None, None]],
            "a,b\n1,x;y;z,\n": [["a", "b"], [1, "x;y;z"]],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                rows = [[None if pd.isna(v) else v for v in row] for row in self.rows(text)]
                self.assertEqual(rows, expected)

    def test_decimal_commas(self):
        cases = {
            "a;b\n1,50;x\n1.234,5;y\n-2;z\n": [1.5, 1234.5, -2],
            "a;b\n1.234;0,5\n2.000;1,5\n": [1234, 2000],  # Column b shows the format.
            "a;b\n1.5;x\n2.25;y\n": [1.5, 2.25],
            "a\tb\n1,234\tx\n5,678\ty\n": ["1,234", "5,678"],  # Could mean either.
            'a,b\n"1,50",x\n': ["1,50"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual([row[0] for row in self.rows(text)[1:]], expected)

    def test_unsuitable_files_are_rejected(self):
        cases = {
            "spreadsheet": b"PK\x03\x04rest",
            "binary": b"a,b\n\x00,1\n",
            "damaged utf-8": "name\nCafé\n".encode() + b"\xff\n",
            "extra values": b"a,b\n1,2,3\n",
        }
        for label, data in cases.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, "table.csv"):
                self.read(data)

    def test_header_text_containing_another_separator(self):
        table = self.read(b'name;"a, b, c";price, EUR\nSeed;1;2\n')
        self.assertEqual(list(table.columns), ["name", "a, b, c", "price, EUR"])

    def test_single_column(self):
        self.assertEqual(self.read(b"name\nSeed\n")["name"].tolist(), ["Seed"])

    def test_unreadable_file_is_named_in_the_error(self):
        with self.assertRaisesRegex(ValueError, "table.csv"):
            self.read(b"")


if __name__ == "__main__":
    unittest.main()
