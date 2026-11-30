import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chronoregnet import cli


class CommandLineTests(unittest.TestCase):
    def test_leaf_arguments_and_return_code_are_preserved(self):
        for key, (module_name, prefix) in cli.COMMANDS.items():
            with self.subTest(command=key):
                entry = Mock(return_value=7)
                with patch.object(cli.importlib, "import_module", return_value=SimpleNamespace(main=entry)) as imported:
                    result = cli.main([*key, "--example", "a path with spaces"])
                imported.assert_called_once_with(module_name)
                entry.assert_called_once_with([*prefix, "--example", "a path with spaces"])
                self.assertEqual(result, 7)

    def test_help_reaches_leaf_parser(self):
        entry = Mock(return_value=None)
        with patch.object(cli.importlib, "import_module", return_value=SimpleNamespace(main=entry)):
            self.assertEqual(cli.main(["phase", "train", "--help"]), 0)
        entry.assert_called_once_with(["--help"])
