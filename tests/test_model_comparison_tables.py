"""Presentation checks against saved results; no inference or notebook execution."""
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis.model_comparison_tables import ModelComparisonTables, CONDITIONS, _sha


class ModelComparisonTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = ModelComparisonTables()

    def tearDown(self):
        plt.close("all")

    def test_all_conditions_efforts_and_seeds_remain_distinct(self):
        data = self.tables.data
        self.assertEqual(len(data), 36)
        self.assertEqual(data.model_key.nunique(), 14)
        for effort in ("terra_low", "terra_high"):
            self.assertEqual(set(data[data.model_key == effort].condition), set(CONDITIONS))
        encoders = data[data.model_key.str.startswith("encoder_")]
        self.assertEqual(len(encoders), 3)
        self.assertEqual(set(encoders.condition), {"encoder"})
        high = data[(data.model_key == "terra_high") & (data.condition == "five_enforced")].iloc[0]
        source = pd.read_csv(self.tables.results_dir / "terra_reasoning_comparison/quality_summary.csv")
        expected = source[(source.effort == "high") & (source.condition == "five_enforced")].iloc[0]
        self.assertAlmostEqual(high.in_accuracy, expected.in_accuracy)

    def test_cost_and_validity_denominators_are_preserved(self):
        data = self.tables.data
        self.assertTrue(data[data.deployment != "API"].api_known_test_cost_usd.isna().all())
        self.assertTrue(data[data.deployment != "API"].api_unknown_usage_n.isna().all())
        low = data[(data.model_key == "terra_low") & (data.condition == "five_enforced")].iloc[0]
        self.assertEqual(low.api_unknown_usage_n, 2)
        self.assertEqual(low.n_all, 4067)
        self.assertAlmostEqual(low.valid_all_rate, 4065 / 4067)
        self.assertEqual(low.banking_n, 24)
        self.assertEqual(low.banking_correct_n, 23)

    def test_synthetic_set_is_shown_beside_not_pooled_with_test_cases(self):
        source = pd.read_csv(self.tables.results_dir / "synthetic_banking_oos_v4/oos_rejection.csv").set_index("profile")
        routing = self.tables.routing_table("zs_prompt_only").comparison_table
        self.assertIn("Synthetic", routing[0, 6].get_text().get_text())
        phi = list(self.tables._condition_rows("zs_prompt_only").model_key).index("phi4") + 1
        self.assertEqual(routing[phi, 5].get_text().get_text().split("\n")[0], "0/24")
        self.assertEqual(routing[phi, 6].get_text().get_text().split("\n")[0], f"0/{source.loc['phi4:zs_prompt_only', 'n']}")
        table = self.tables.synthetic_oos_table().comparison_table
        seed = list(self.tables.data.model_key.unique()).index("encoder_42") + 1
        r = source.loc["encoder_42:encoder"]
        self.assertEqual(table[seed, 4].get_text().get_text().split("\n")[0], f"{r.rejected}/{r.n}")
        self.assertIn("98 invalid", table[3, 3].get_text().get_text())

    def test_currency_and_export_do_not_modify_sources(self):
        fig = self.tables.terra_reasoning_table()
        cell = fig.comparison_table[1, 7].get_text()
        self.assertEqual(cell.get_text().count("$"), 2)
        self.assertFalse(cell.get_parse_math())
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.tables.save_all(tmp, condition="five_enforced", formats=("png",), dpi=60)
            self.assertEqual(len(paths), 5)
            self.assertTrue(all(p.is_file() for p in paths.values()))
            exported = pd.read_csv(Path(tmp) / "all_model_metrics.csv")
            self.assertEqual(len(exported), 36)
        for name, digest in self.tables._sources.items():
            self.assertEqual(_sha(self.tables.results_dir / name), digest)


if __name__ == "__main__":
    unittest.main()
