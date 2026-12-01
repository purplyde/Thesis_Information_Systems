# Terra evaluation completed

All **12,201 / 12,201 first attempts** have terminal records. Each condition has
4,067 unique cases in the frozen order, with no missing or extra cases.

The final attempt ended on **2026-10-28 at 02:01:05 CET**. The worker exited with
code zero and the supervisor reports `completed`. There are 12,197 completed
provider responses and four preserved HTTP failures (three 503, one 500). No
failed case was retried. No worker or supervisor is running.

Read `EVALUATION_REPORT.md` for descriptive results, known cost and limitations.
`evaluation_completion.json` audits every request, response, score, case order and
usage record. `evaluation_independent_checks.json` cross-checks the main metrics
with scikit-learn and reconciles the per-request cost ledger. All original local
results and the 120 protected experiment files are unchanged.

The next step is a separate combined Chapter 4 analysis with Terra and the local
models, including paired intervals/tests and costs. Preserve the original exports.
