"""Regression checks for package entry points and relocated browser assets."""

import importlib
from pathlib import Path
import pkgutil
import sys
import unittest
from unittest.mock import patch

import ludus_magnus
from ludus_magnus.experiments.run_legality_overnight import run
from ludus_magnus.play import ROOT


class ProjectLayoutTests(unittest.TestCase):
    def test_all_package_modules_import(self):
        for module in pkgutil.walk_packages(
            ludus_magnus.__path__, ludus_magnus.__name__ + "."
        ):
            with self.subTest(module=module.name):
                importlib.import_module(module.name)

    def test_experiment_launches_module_with_current_interpreter(self):
        with patch(
            "ludus_magnus.experiments.run_legality_overnight.subprocess.run"
        ) as launch:
            run("ludus_magnus.training.train_joint", "--epochs", 3)
        launch.assert_called_once_with(
            [sys.executable, "-u", "-m", "ludus_magnus.training.train_joint",
             "--epochs", "3"],
            check=True,
        )

    def test_assets_and_sample_data_stay_at_repository_root(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        self.assertTrue((ROOT / "web" / "board.html").is_file())
        self.assertTrue((ROOT / "data" / "games.pgn").is_file())


if __name__ == "__main__":
    unittest.main()
