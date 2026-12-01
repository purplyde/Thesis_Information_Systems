# Synthetic banking out-of-scope results

Quality review: 2026-11-02. All 36 configurations have exactly 98 unique approved queries and matching first-attempt submission journals (3,528 responses). Manifest checksums, query text and reference labels passed. Independently rerunning the frozen validator and scorer reproduces all saved scores; CSV counts match the raw records. See `quality_audit.json` for checks.

Each query should receive `None_of_the_above`. Scores below are valid correct rejections / 98; invalid responses count as failures. Conditions: zero-shot with schema enforcement, five-shot with enforcement, and zero-shot with prompt instructions only.

| Model | Zero-shot enforced | Five-shot enforced | Prompt only |
|---|---:|---:|---:|
| llama32 | 4/98 (4.1%) | 2/98 (2.0%) | 4/98 (4.1%) |
| ministral3 | 31/98 (31.6%) | 61/98 (62.2%) | 0/98 (0.0%) |
| phi4 | 94/98 (95.9%) | 94/98 (95.9%) | 0/98 (0.0%) |
| magistral | 82/98 (83.7%) | 77/98 (78.6%) | 80/98 (81.6%) |
| qwen38 | 98/98 (100.0%) | 88/98 (89.8%) | 98/98 (100.0%) |
| muse | 98/98 (100.0%) | 95/98 (96.9%) | 98/98 (100.0%) |
| exaone4 | 86/98 (87.8%) | 93/98 (94.9%) | 74/98 (75.5%) |
| scout | 73/98 (74.5%) | 91/98 (92.9%) | 73/98 (74.5%) |
| gptoss | 91/98 (92.9%) | 88/98 (89.8%) | 91/98 (92.9%) |
| terra_low | 98/98 (100.0%) | 98/98 (100.0%) | 98/98 (100.0%) |
| terra_high | 98/98 (100.0%) | 98/98 (100.0%) | 98/98 (100.0%) |

Encoder seeds 13, 42 and 2026 rejected 69/98 (70.4%), 72/98 (73.5%) and 79/98 (80.6%), respectively.

Both Terra reasoning settings scored 98/98 in every condition, with no invalid outputs. All 588 API requests and returned model IDs confirm gpt-6.1-terra with the intended low/high reasoning setting. High reasoning has no observed rejection-rate advantage on this set. A single 98/98 condition has an exact 95% interval of 96.3%–100%; perfect sample performance does not establish perfect population performance. Conditions reuse the same queries and should not be pooled as independent evidence.

Qwen and Muse also rejected 98/98 in both zero-shot conditions. Five-shot prompting is not uniformly beneficial: it improves Ministral, Scout and EXAONE, but reduces Qwen and Magistral scores. These are descriptive comparisons, not significance claims.

Invalid outputs: 235 JSON parsing failures, 20 schema violations and one timeout (256 total). All 98 prompt-only outputs from Phi-4 and all 98 from Ministral failed JSON parsing; examples contain Markdown code fences, which the frozen strict validator rejects. Their 0% scores in that condition measure failure of the required output contract and should not be interpreted as proof that every underlying intent decision was wrong. Qwen five-shot has seven JSON parsing failures and one timeout. Other invalid counts are in invalid_responses.csv.

This human-approved synthetic set evaluates rejection only. It cannot establish in-scope accuracy, false-rejection rate, overall model superiority, or deployment suitability. It remains separate from the 24 banking out-of-scope cases in the frozen test; the CSV reports that comparison without pooling the datasets.

Raw responses, submission journals, settings, model metadata and resource/server logs are preserved under runs/synthetic_oos/banking77_main_v1_synthetic_banking_oos_v4/.
