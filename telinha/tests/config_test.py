"""Local .env parsing and environment precedence."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telinha.config import load_env


class ConfigTest(unittest.TestCase):
    def test_loads_telinha_values_without_overriding_process_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# local settings\n"
                            "TELINHA_GOOGLE_MAPS_KEY='sample-key'\n"
                            "TELINHA_THEME=bright\n"
                            "UNRELATED_VALUE=ignored\n")
            with patch.dict(os.environ, {"TELINHA_THEME": "dark"}):
                os.environ.pop("TELINHA_GOOGLE_MAPS_KEY", None)
                os.environ.pop("UNRELATED_VALUE", None)
                self.assertEqual(load_env(path), path)
                self.assertEqual(os.environ["TELINHA_GOOGLE_MAPS_KEY"], "sample-key")
                self.assertEqual(os.environ["TELINHA_THEME"], "dark")
                self.assertNotIn("UNRELATED_VALUE", os.environ)


if __name__ == "__main__":
    unittest.main()
