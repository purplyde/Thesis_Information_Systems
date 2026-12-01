"""Matplotlib tables from saved Chapter 4 exports; no inference or notebook edits.

Notebook use::

    from analysis.model_comparison_tables import ModelComparisonTables
    tables = ModelComparisonTables()
    tables.show_all(condition="zs_enforced")

Individual methods return matplotlib.figure.Figure; ``save_all`` writes PNG/PDF
and the normalized 36-profile data to a separate presentation-results folder.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("zs_enforced", "five_enforced", "zs_prompt_only")
CONDITION_LABELS = {
    "zs_enforced": "Zero-shot enforced",
    "five_enforced": "Five-example enforced",
    "zs_prompt_only": "Zero-shot prompt-only",
}
MODEL_LABELS = {
    "llama32": "Llama 3.2 3B",
    "ministral3": "Ministral 3 8B",
    "phi4": "Phi-4",
    "magistral": "Magistral Small",
    "qwen38": "Qwen3.8 27B",
    "muse": "Muse Glimmer 30B",
    "exaone4": "EXAONE 4.0 32B",
    "scout": "Llama 4 Scout 17B-16E",
    "gptoss": "GPT-OSS 120B (medium)",
    "terra_low": "GPT-6.1 Terra (low)",
    "terra_high": "GPT-6.1 Terra (high)*",
    "encoder_13": "DeBERTa-v3-large / seed 13",
    "encoder_42": "DeBERTa-v3-large / seed 42",
    "encoder_2026": "DeBERTa-v3-large / seed 2026",
}
MODEL_ORDER = {key: i for i, key in enumerate(MODEL_LABELS)}
SOURCE_FILES = (
    "4_1_in_scope_quality.csv", "4_2_validity.csv", "4_3_oos_rejection.csv",
    "4_4_latency.csv", "profile_model_mapping.csv",
    "terra_reasoning_comparison/quality_summary.csv",
    "terra_reasoning_comparison/oos_rejection.csv",
    "terra_reasoning_comparison/latency.csv",
    "terra_reasoning_comparison/cost_and_tokens.csv",
    "terra_reasoning_comparison/primary_accuracy_comparisons.csv",
)
# Written by scripts/run_synthetic_oos.py; optional so the main tables work before that run.
SYNTHETIC_FILE = "synthetic_banking_oos_v4/oos_rejection.csv"
# Dark purple title, near-black header, purple API rows, light-grey stripes and grid, green encoder rows.
TITLE, HEADER, TEXT, MUTED = "#1B001B", "#00001B", "#000000", "#463E53"
API_ROW, ENCODER_ROW, STRIPE, GRID = "#F2ECFA", "#F0F6F1", "#F4F4F4", "#D4D4D4"


def _pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _figure(title, subtitle, columns, rows, widths, model_keys, notes, *, bold=(), row_height=.48, width=14.5):
    """Lay out a vector table with fixed print dimensions and explicit footnotes."""
    header_height = .62
    footer_height = .29 * len(notes) + .26
    table_height = header_height + row_height * len(rows)
    height = 1.15 + table_height + footer_height
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42, "text.parse_math": False,
                         "svg.fonttype": "none", "text.usetex": False}):
        fig = plt.figure(figsize=(width, height), dpi=120, facecolor="white")
        fig.text(.035, 1 - .38 / height, title, fontsize=18, weight="bold", color=TITLE, va="center")
        fig.text(.035, 1 - .79 / height, subtitle, fontsize=10.5, color=MUTED, va="center")
        ax = fig.add_axes([.035, footer_height / height, .93, table_height / height])
        ax.set_axis_off()
        table = ax.table(cellText=rows, colLabels=columns, colWidths=np.asarray(widths) / sum(widths),
                         cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        bold = set(bold)
        for (r, c), cell in table.get_celld().items():
            cell.set_height((header_height if r == 0 else row_height) / table_height)
            cell.set_linewidth(.5)
            cell.set_edgecolor(GRID if r else HEADER)
            cell.PAD = .06
            text = cell.get_text()
            text.set_fontsize(10.5 if r == 0 else 11)
            if r == 0:
                cell.set_facecolor(HEADER)
                text.set_color("white")
                text.set_weight("bold")
            else:
                key = model_keys[r - 1]
                color = API_ROW if key.startswith("terra_") else ENCODER_ROW if key.startswith("encoder_") else STRIPE if r % 2 == 0 else "white"
                cell.set_facecolor(color)
                text.set_color(TEXT)
                if (r - 1, c) in bold:
                    text.set_weight("bold")
            if c == 0:
                text.set_ha("left")
        for i, line in enumerate(notes):
            fig.text(.035, (footer_height - .24 - .29 * i) / height, line,
                     fontsize=9.2, color=MUTED, va="top")
        # Keep the table accessible for notebook styling without using global state.
        fig.comparison_table = table
    return fig


class ModelComparisonTables:
    """Load the completed 36 profiles and render consistent model comparisons.

    ``results_dir`` defaults relative to this module, independent of notebook cwd.
    Original exports and all inference settings remain read-only. Encoder seeds
    are never pooled or copied into prompt conditions.
    """

    def __init__(self, results_dir: str | Path | None = None):
        self.results_dir = Path(results_dir) if results_dir is not None else ROOT / "results/chapter4"
        missing = [name for name in SOURCE_FILES if not (self.results_dir / name).is_file()]
        if missing:
            raise FileNotFoundError("Missing saved exports: " + ", ".join(missing))
        self._sources = {name: _sha(self.results_dir / name) for name in SOURCE_FILES}
        self._frames = {name: pd.read_csv(self.results_dir / name) for name in SOURCE_FILES}
        self._data = self._load_profiles()
        self._synthetic = self._load_synthetic()
        self._primary = self._frames["terra_reasoning_comparison/primary_accuracy_comparisons.csv"].copy()
        if len(self._primary) != 3 or set(self._primary.condition) != set(CONDITIONS):
            raise ValueError("Expected the three separately planned Terra comparisons.")
        for r in self._primary.itertuples():
            pair = self._data[(self._data.model_key.isin(["terra_low", "terra_high"])) &
                               (self._data.condition == r.condition)].set_index("model_key")
            observed = (pair.loc["terra_high", "in_accuracy"] - pair.loc["terra_low", "in_accuracy"]) * 100
            if r.n != self.n_in or not np.isclose(observed, r.accuracy_difference_pp, atol=1e-10, rtol=0):
                raise ValueError("Saved paired comparisons and absolute quality estimates disagree.")

    @property
    def data(self) -> pd.DataFrame:
        """A copy of the normalized saved results, one row per evaluated profile."""
        return self._data.copy()

    def _load_profiles(self):
        frames = self._frames
        quality = frames["4_1_in_scope_quality.csv"].set_index("profile")
        validity = frames["4_2_validity.csv"].groupby("profile")[["n", "valid_n"]].sum()
        mapping = frames["profile_model_mapping.csv"].set_index("profile")
        rows = []
        for profile, q in quality.iterrows():
            model, condition = profile.split(":")
            key = "terra_low" if model == "api" else model
            row = q.to_dict()
            row.update(profile=profile, model_key=key, model_name=MODEL_LABELS[key], condition=condition,
                       upstream_model=mapping.loc[profile, "model"],
                       deployment="API" if model == "api" else "University",
                       n_all=int(validity.loc[profile, "n"]), valid_all_n=int(validity.loc[profile, "valid_n"]))
            oos = frames["4_3_oos_rejection.csv"].query("profile == @profile").set_index("domain")
            timing = frames["4_4_latency.csv"].query("profile == @profile").set_index("scope")
            self._add_oos_and_latency(row, oos, timing, high=False)
            rows.append(row)
        hq = frames["terra_reasoning_comparison/quality_summary.csv"].query("effort == 'high'")
        for q in hq.to_dict("records"):
            condition = q["condition"]
            timing = frames["terra_reasoning_comparison/latency.csv"].query(
                "effort == 'high' and condition == @condition").set_index("scope")
            oos = frames["terra_reasoning_comparison/oos_rejection.csv"].query(
                "effort == 'high' and condition == @condition").set_index("domain")
            valid = timing.n * timing.valid_completion_rate
            if not np.allclose(valid, np.rint(valid), rtol=0, atol=1e-7):
                raise ValueError("High validity rates cannot be reconciled with counts.")
            row = {"profile": "terra_high:" + condition, "model_key": "terra_high", "model_name": MODEL_LABELS["terra_high"],
                   "condition": condition, "upstream_model": "gpt-6.1-terra", "deployment": "API",
                   "n_in": q["n_in"], "successes": q["correct"], "n_all": int(timing.n.sum()),
                   "valid_all_n": int(np.rint(valid).sum()), "valid_in_rate": timing.loc["in", "valid_completion_rate"],
                   "accuracy_given_valid": q["correct"] / round(valid.loc["in"]) if round(valid.loc["in"]) else np.nan,
                   "invalid_in_n": int(timing.loc["in", "n"] - round(valid.loc["in"]))}
            for metric in ("in_accuracy", "macro_f1", "false_rejection"):
                for suffix in ("", "_ci_low", "_ci_high"):
                    row[metric + suffix] = q[metric + suffix]
            self._add_oos_and_latency(row, oos, timing, high=True)
            rows.append(row)
        data = pd.DataFrame(rows)
        if len(data) != 36 or data.profile.duplicated().any() or data.model_key.nunique() != 14:
            raise ValueError("Expected 36 distinct profiles: 11 generative settings x 3 conditions + 3 encoder seeds.")
        if not (data.groupby("model_key").size().loc[list(MODEL_LABELS)[:11]] == 3).all():
            raise ValueError("A generative configuration is missing a prompt condition.")
        if set(data[data.model_key.str.startswith("encoder_")].condition) != {"encoder"}:
            raise ValueError("Encoder seed rows must remain supervised configurations.")
        if data.n_in.nunique() != 1 or data.n_all.nunique() != 1 or data.oos_n.nunique() != 1 or data.banking_n.nunique() != 1:
            raise ValueError("Comparison denominators differ across profiles.")
        self.n_in, self.n_all = int(data.n_in.iloc[0]), int(data.n_all.iloc[0])
        self.n_oos, self.n_banking = int(data.oos_n.iloc[0]), int(data.banking_n.iloc[0])
        data["valid_all_rate"] = data.valid_all_n / data.n_all
        for name in ("n_in", "successes", "n_all", "valid_all_n", "invalid_in_n", "oos_n", "oos_correct_n",
                     "banking_n", "banking_correct_n", "censored_n"):
            data[name] = data[name].astype(int)
        data["api_known_test_cost_usd"] = np.nan
        data["api_unknown_usage_n"] = np.nan
        costs = self._frames["terra_reasoning_comparison/cost_and_tokens.csv"]
        for r in costs.to_dict("records"):
            mask = (data.model_key == "terra_" + r["effort"]) & (data.condition == r["condition"])
            if mask.sum() != 1 or r["phase"] != "test" or r["n_attempts"] != self.n_all:
                raise ValueError("API cost scope differs from the evaluated condition.")
            data.loc[mask, "api_known_test_cost_usd"] = r["known_cost_usd_before_tax"]
            data.loc[mask, "api_unknown_usage_n"] = r["usage_missing_n"]
        if data[data.deployment == "API"].api_known_test_cost_usd.isna().any():
            raise ValueError("An API condition has no saved cost ledger.")
        data["api_unknown_usage_n"] = data.api_unknown_usage_n.astype("Int64")
        for q in self._frames["terra_reasoning_comparison/quality_summary.csv"].query("effort == 'low'").to_dict("records"):
            original = data[(data.model_key == "terra_low") & (data.condition == q["condition"])].iloc[0]
            for metric in ("in_accuracy", "macro_f1", "false_rejection"):
                if not np.isclose(original[metric], q[metric], atol=1e-12, rtol=0):
                    raise ValueError("The original and paired low-result exports disagree.")
        data["_model_order"] = data.model_key.map(MODEL_ORDER)
        return data.sort_values(["_model_order", "condition"]).drop(columns="_model_order").reset_index(drop=True)

    def _load_synthetic(self):
        """The separate synthetic banking OOS set, keyed by model and condition; never pooled with the test set."""
        path = self.results_dir / SYNTHETIC_FILE
        if not path.is_file():
            return None
        self._sources[SYNTHETIC_FILE] = _sha(path)
        frame = pd.read_csv(path)
        frame[["model_key", "condition"]] = frame.profile.str.split(":", expand=True)
        known = set(zip(self._data.model_key, self._data.condition))
        if frame.profile.duplicated().any() or not set(zip(frame.model_key, frame.condition)) <= known:
            raise ValueError("Synthetic results name a profile outside the evaluated configurations.")
        if frame.n.nunique() != 1:
            raise ValueError("Synthetic denominators differ across profiles.")
        self.n_synthetic = int(frame.n.iloc[0])
        return frame.set_index(["model_key", "condition"])

    @property
    def has_synthetic(self) -> bool:
        return self._synthetic is not None

    def _synthetic_cell(self, key, condition, *, invalid=False):
        if not self.has_synthetic or (key, condition) not in self._synthetic.index:
            return "—"
        r = self._synthetic.loc[(key, condition)]
        first = f"{int(r.rejected)}/{int(r.n)}" + (f" · {int(r.invalid)} invalid" if invalid and r.invalid else "")
        return f"{first}\n[{_pct(r.ci_low, 1)}, {_pct(r.ci_high, 1)}]"

    @staticmethod
    def _add_oos_and_latency(row, oos, timing, *, high):
        for domain, prefix in [("pooled", "oos"), ("banking", "banking")]:
            r = oos.loc[domain]
            row.update({prefix + "_n": int(r["n"]), prefix + "_recall": r["recall"],
                        prefix + "_correct_n": int(r["correct_rejections" if high else "valid_fallback_n"]),
                        prefix + "_ci_low": r["ci_low"], prefix + "_ci_high": r["ci_high"]})
        for name in ("latency_median_s", "latency_p95_s", "censored_n"):
            row[name] = timing.loc["in", name]

    def _condition_rows(self, condition):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
        return self._data[self._data.condition.isin([condition, "encoder"])].reset_index(drop=True)

    def accuracy_table(self) -> Figure:
        """All conditions, pointwise accuracy CIs, and all three supervised seeds."""
        rows, keys, bold = [], list(MODEL_LABELS), []
        all_conditions = (*CONDITIONS, "encoder")
        maxima = self._data.groupby("condition").in_accuracy.max()
        for i, key in enumerate(keys):
            subset = self._data[self._data.model_key == key].set_index("condition")
            cells = [MODEL_LABELS[key]]
            for j, condition in enumerate(all_conditions, 1):
                if condition not in subset.index:
                    cells.append("—")
                    continue
                r = subset.loc[condition]
                cells.append(f"{_pct(r.in_accuracy)}\n[{_pct(r.in_accuracy_ci_low)}, {_pct(r.in_accuracy_ci_high)}]")
                if np.isclose(r.in_accuracy, maxima[condition], rtol=0, atol=1e-12):
                    bold.append((i, j))
            rows.append(cells)
        return _figure("Supported-intent accuracy across all configurations",
            f"{self.n_in:,} supported test queries per profile  |  Percent, with pointwise 95% bootstrap intervals",
            ["Model / evaluated setting", "Zero-shot\nenforced", "Five-example\nenforced", "Zero-shot\nprompt-only", "Supervised\nencoder"],
            rows, [3.8, 2.05, 2.05, 2.05, 2.05], keys,
            ["Failures and false rejections count as incorrect. Bold = highest point estimate per column; it does not indicate significance.",
             "Purple: API settings; green: three separate DeBERTa seeds. No averaging across seeds or selection of a best prompt condition.",
             "GPT-OSS used native medium reasoning; Terra effort was explicit. * Terra high is an exploratory extension chosen after seeing low results."],
            bold=bold, row_height=.54)

    def routing_table(self, condition="zs_enforced") -> Figure:
        """Accuracy, F1 and the rejection tradeoff at a fixed prompt condition."""
        data = self._condition_rows(condition)
        rows = []
        for r in data.itertuples():
            banking = f"{r.banking_correct_n}/{r.banking_n}\n[{_pct(r.banking_ci_low, 1)}, {_pct(r.banking_ci_high, 1)}]"
            row = [r.model_name, _pct(r.in_accuracy), _pct(r.macro_f1), _pct(r.false_rejection), _pct(r.oos_recall), banking]
            if self.has_synthetic:
                row.append(self._synthetic_cell(r.model_key, r.condition))
            rows.append(row)
        columns = ["Model / evaluated setting", "Intent\naccuracy ↑", "Macro-F1\n↑", "False\nrejection ↓", "Pooled OOS\nrejection ↑",
                   "Test banking OOS:\ncorrect [95% CI, %]"]
        widths = [3.6, 1.25, 1.15, 1.3, 1.45, 2.35]
        notes = [f"Accuracy, F1 and false rejection: {self.n_in:,} supported queries. False rejection = a supported query routed to None_of_the_above.",
                 f"Pooled OOS: {self.n_oos:,} test queries (includes the uncertain stratum). Test banking OOS: only {self.n_banking} cases; exact intervals show the sparse evidence."]
        if self.has_synthetic:
            columns.append("Synthetic banking OOS:\ncorrect [95% CI, %]")
            widths.append(2.35)
            notes.append(f"Synthetic banking OOS: {self.n_synthetic} human-approved synthetic requests, a separate set reported beside the test cases, never pooled with them.")
        notes.append("All rates are percentages. Higher OOS rejection can coexist with more false rejections. * Terra high is exploratory.")
        return _figure("Routing quality and rejection behaviour",
            CONDITION_LABELS[condition] + " for every generative model; supervised encoder seeds shown alongside",
            columns, rows, widths, data.model_key.tolist(), notes, row_height=.51, width=16.5 if self.has_synthetic else 14.5)

    def synthetic_oos_table(self) -> Figure:
        """All conditions on the separate synthetic banking OOS set; mirrors the accuracy table's layout."""
        if not self.has_synthetic:
            raise FileNotFoundError("No saved synthetic results: " + str(self.results_dir / SYNTHETIC_FILE))
        rows, keys, bold = [], list(MODEL_LABELS), []
        all_conditions = (*CONDITIONS, "encoder")
        maxima = self._synthetic.groupby(level="condition").rejected.max()
        for i, key in enumerate(keys):
            cells = [MODEL_LABELS[key]]
            for j, condition in enumerate(all_conditions, 1):
                cells.append(self._synthetic_cell(key, condition, invalid=True))
                if (key, condition) in self._synthetic.index and self._synthetic.loc[(key, condition)].rejected == maxima[condition]:
                    bold.append((i, j))
            rows.append(cells)
        format_failures = [f"{MODEL_LABELS[k]} {CONDITION_LABELS[c].lower()}" for (k, c), r in self._synthetic.iterrows()
                           if r.invalid == r.n]
        notes = [f"Every one of the {self.n_synthetic} human-approved synthetic banking requests should be answered None_of_the_above. Invalid outputs count as failures.",
                 f"Exact 95% intervals in %: even {self.n_synthetic}/{self.n_synthetic} has a lower bound below 100. Conditions reuse the same queries, so they are not independent evidence."]
        if format_failures:
            notes.append("All outputs failed the JSON format check for " + " and ".join(format_failures) + "; that measures the output contract, not intent decisions.")
        notes += ["Reported beside, never pooled with, the test set's banking OOS cases. Bold = highest count per column; it does not indicate significance.",
                  "Purple: API settings; green: three separate DeBERTa seeds. * Terra high is an exploratory extension chosen after seeing low results."]
        return _figure("Rejection of synthetic banking out-of-scope requests",
            f"{self.n_synthetic} human-approved synthetic requests no supported intent covers  |  Correct rejections, with exact 95% intervals in %",
            ["Model / evaluated setting", "Zero-shot\nenforced", "Five-example\nenforced", "Zero-shot\nprompt-only", "Supervised\nencoder"],
            rows, [3.8, 2.05, 2.05, 2.05, 2.05], keys, notes, bold=bold, row_height=.54)

    def operations_table(self, condition="zs_enforced") -> Figure:
        """Validity and measured latency; known API expenditure as a footnote, since only Terra has it."""
        data = self._condition_rows(condition)
        rows = []
        for r in data.itertuples():
            rows.append([r.model_name, r.deployment, _pct(r.valid_all_rate), f"{r.latency_median_s:.3f}",
                         f"{r.latency_p95_s:.3f}", str(int(r.censored_n))])
        api = data[data.deployment == "API"].set_index("model_key")
        spend = []
        for key in ("terra_low", "terra_high"):
            r = api.loc[key]
            unknown = int(r.api_unknown_usage_n)
            spend.append(f"{MODEL_LABELS[key].removeprefix('GPT-6.1 ')} ${r.api_known_test_cost_usd:.4f}"
                         + (f" ({unknown} bill{'s' if unknown != 1 else ''} unknown)" if unknown else ""))
        return _figure("Validity, response time and known API expenditure",
            CONDITION_LABELS[condition] + " for generative models; supervised encoder seeds shown alongside",
            ["Model / evaluated setting", "Deployment", "Valid\noutputs, %", "Median\nseconds ↓", "p95\nseconds ↓", "Censored\ntimeouts"],
            rows, [3.65, 1.3, 1.25, 1.2, 1.2, 1.2], data.model_key.tolist(),
            [f"Valid outputs: all {self.n_all:,} cases. Latency and censored timeouts: {self.n_in:,} supported queries; correctness is not required for the median/p95.",
             "University = local university server; API timings from the Mac. Shared server hardware, different dates, sequential requests; not throughput tests.",
             f"Known API expenditure for these {self.n_all:,} test attempts, before tax, pilots excluded: " + "; ".join(spend) + ".",
             "Local running, training and loading costs are unmeasured, not zero. Purple: API; green: encoder seeds. * Terra high is exploratory."], row_height=.48)

    def terra_reasoning_table(self) -> Figure:
        """The separately planned paired comparisons; not a new overall ranking."""
        rows = []
        for condition in CONDITIONS:
            sub = self._data[(self._data.model_key.isin(["terra_low", "terra_high"])) &
                             (self._data.condition == condition)].set_index("model_key")
            a, b = sub.loc["terra_low"], sub.loc["terra_high"]
            r = self._primary.set_index("condition").loc[condition]
            delta = f"{r.accuracy_difference_pp:+.2f}\n[{r.accuracy_ci_low_pp:+.2f}, {r.accuracy_ci_high_pp:+.2f}]"
            rows.append([CONDITION_LABELS[condition], _pct(a.in_accuracy), _pct(b.in_accuracy), delta,
                         f"{int(r.high_correct_low_wrong)} / {int(r.low_correct_high_wrong)}", f"{r.p_holm:.3f}",
                         f"{a.latency_median_s:.3f} → {b.latency_median_s:.3f}",
                         f"${a.api_known_test_cost_usd:.4f} → ${b.api_known_test_cost_usd:.4f}"])
        no_clear_difference = bool(((self._primary.accuracy_ci_low_pp <= 0) & (self._primary.accuracy_ci_high_pp >= 0) &
                                    (self._primary.p_holm >= .05)).all())
        inference_note = ("All pointwise intervals include zero; no difference is significant at 0.05 after Holm. This does not establish equivalence or absence of an effect."
                          if no_clear_difference else "Use the paired intervals and Holm p-values together; no equivalence margin or equivalence test was specified.")
        missing = self._data[self._data.deployment == "API"].groupby("model_key").api_unknown_usage_n.sum()
        return _figure("Terra reasoning: paired accuracy, latency and expenditure",
            "Exploratory paired high-minus-low analysis  |  Same frozen prompts, cases and execution limits",
            ["Condition", "Low\naccuracy, %", "High\naccuracy, %", "Change, pp\n[paired 95% CI]", "Corrected /\nlost correct", "Holm\np", "Median seconds\nlow → high", "Known test USD\nlow → high"],
            rows, [2.5, 1.05, 1.05, 1.75, 1.3, .7, 1.8, 2.15], ["terra_low"] * 3,
            ["Exact paired McNemar tests; Holm across these three accuracy comparisons. Bootstrap: 2,000 paired resamples, seed 42, by reference intent.",
             inference_note,
             f"Latency: supported queries. Cost: {self.n_all:,} test attempts per condition; known usage only. {int(missing['terra_low'])} low / {int(missing['terra_high'])} high bills unknown; pilots excluded.",
             "Chosen after seeing low results; unpinned alias, execution time and stochastic variation prevent an isolated causal claim about internal reasoning."], row_height=.65)

    def plot_all(self, condition="zs_enforced") -> dict[str, Figure]:
        """Return four figures, five with synthetic results, without displaying, saving or modifying source data."""
        self._condition_rows(condition)
        figures = {"accuracy_by_condition": self.accuracy_table(),
                   "routing_" + condition: self.routing_table(condition),
                   "operations_" + condition: self.operations_table(condition),
                   "terra_reasoning_effect": self.terra_reasoning_table()}
        if self.has_synthetic:
            figures["synthetic_banking_oos"] = self.synthetic_oos_table()
        return figures

    def show_all(self, condition="zs_enforced") -> None:
        """Display the tables in a notebook cell."""
        self.plot_all(condition)
        plt.show()

    def save_all(self, output_dir: str | Path | None = None, *, condition="all", formats=("png", "pdf"), dpi=200) -> dict[str, Path]:
        """Save 8 tables for all conditions, or 4 for one, plus the synthetic table if saved; return paths.

        Existing inference/analysis exports are never overwritten. The default
        destination is ``results/chapter4/model_comparison_tables/``.
        """
        selected = CONDITIONS if condition == "all" else (condition,)
        for c in selected:
            self._condition_rows(c)
        if not formats or not set(formats) <= {"png", "pdf", "svg"}:
            raise ValueError("formats must contain png, pdf and/or svg")
        output = Path(output_dir) if output_dir is not None else self.results_dir / "model_comparison_tables"
        output.mkdir(parents=True, exist_ok=True)
        paths = {}

        def save(name, fig):
            try:
                for extension in formats:
                    path = output / (name + "." + extension)
                    fig.savefig(path, dpi=dpi, facecolor="white")
                    paths[name + "." + extension] = path
            finally:
                plt.close(fig)

        save("accuracy_by_condition", self.accuracy_table())
        save("terra_reasoning_effect", self.terra_reasoning_table())
        if self.has_synthetic:
            save("synthetic_banking_oos", self.synthetic_oos_table())
        for c in selected:
            save("routing_" + c, self.routing_table(c))
            save("operations_" + c, self.operations_table(c))
        self.data.to_csv(output / "all_model_metrics.csv", index=False)
        manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "profiles": len(self._data),
                    "source_sha256": self._sources, "module_sha256": _sha(Path(__file__)),
                    "inference_requests_sent": 0, "conditions": list(selected),
                    "versions": {p: importlib.metadata.version(p) for p in ("matplotlib", "numpy", "pandas")},
                    "interpretation": "Read-only presentation of existing estimates; no new statistical tests, profile selection or seed pooling.",
                    "output_sha256": {p.name: _sha(p) for p in paths.values()}}
        manifest["output_sha256"]["all_model_metrics.csv"] = _sha(output / "all_model_metrics.csv")
        (output / "presentation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    args = parser.parse_args()
    tables = ModelComparisonTables(args.results_dir)
    paths = tables.save_all(args.output_dir, condition=args.condition)
    print(f"Saved {len(paths)} PNG/PDF files for {len(tables.data)} profiles.")
    print(next(iter(paths.values())).parent)


if __name__ == "__main__":
    main()
