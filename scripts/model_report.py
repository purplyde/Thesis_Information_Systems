"""Summarize saved development checks using the notebook's actual validator."""
import json
import re
from pathlib import Path

from model_smoke import OUTPUT, ROOT, notebook_validator, save

NAMES = {"llama32": "Llama 3.2 3B", "ministral3": "Ministral 3 8B", "phi4": "Phi-4",
         "magistral": "Magistral Small", "exaone4": "EXAONE 4.0 32B", "qwen38": "Qwen 3.8 27B",
         "muse": "Muse Glimmer 30B", "scout": "Llama 4 Scout", "gptoss": "GPT-OSS-120B",
         "encoder": "DeBERTa-v3-large", "api": "GPT-6.1 Sol (API)"}


def main():
    prompts = json.loads((ROOT / "data/manifests/prompts.json").read_text())
    validate = notebook_validator(prompts["schema"])
    config = json.loads((ROOT / "config/model_smoke.json").read_text())
    rows = []
    original = OUTPUT / "summary.json"
    if original.exists():
        s = json.loads(original.read_text())
        rows.append({"id": "llama32", "status": "tested", "requests": s["n_requests"],
                     "valid": s["valid"], "correct": s["correct"], "load_s": s["model_load_s"],
                     "note": "Initial test used a different three-case validation sample and output budget."})
    for model in config["models"]:
        folder = OUTPUT / model["id"]
        path = folder / "summary.json"
        if not path.exists():
            rows.append({"id": model["id"], "status": "pending"})
            continue
        summary = json.loads(path.read_text())
        responses = folder / "responses.json"
        records = json.loads(responses.read_text()) if responses.exists() else []
        for r in records:
            if "response" not in r:
                continue
            choice = r["response"]["choices"][0]
            validation = validate(r.get("raw", ""), truncated=choice.get("finish_reason") == "length",
                                  refusal=bool(choice["message"].get("refusal")))
            r.update(validation=validation, valid=validation["valid_response"],
                     correct=validation["valid_response"] and validation["parsed_intent"] == r["reference"])
            r["outcome"] = "correct" if r["correct"] else "wrong_intent" if r["valid"] else "invalid_output"
        if records:
            save(responses, records)
        row = {"id": model["id"], "status": summary["status"], "requests": len(records),
               "valid": sum(r.get("valid", False) for r in records),
               "correct": sum(r.get("correct", False) for r in records),
               "load_s": summary.get("load_s"), "gpu_process": summary.get("gpu_process"),
               "server_stopped": summary.get("server_stopped"), "error": summary.get("error"),
               "weights_cached": (Path(config["scratch_cache"]).expanduser() / model["id"] / "artifact.json").exists()}
        if records:
            times = [r["elapsed_s"] for r in records]
            row.update(min_s=min(times), max_s=max(times))
        log = folder / "server.log"
        if log.exists():
            text = log.read_text(errors="replace")
            match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
            if match:
                row["gpu_layers"] = {"offloaded": int(match[1]), "total": int(match[2])}
            overflow = re.search(r"\d+ layers \((\d+) overflowing\)", text)
            if overflow:
                row["cpu_overflow_layers"] = int(overflow[1])
        rows.append(row)
    encoder = OUTPUT / "encoder/summary.json"
    if encoder.exists():
        e = json.loads(encoder.read_text())
        rows.append({"id": "encoder", "status": e["status"], "note": e["purpose"],
                     "forward_s": e.get("forward_s"), "training_step_s": e.get("training_step_s"),
                     "error": e.get("error")})
    rows.append({"id": "api", "status": "not_run", "note": "No OpenAI API key configured; execution switch remains off."})
    save(OUTPUT / "all_models.json", rows)
    lines = ["# University server model runtime checks", "",
             "Development checks on Python 3.11.7 and Quadro RTX 8000 GPU 1. "
             "Three validation queries across three prompt conditions for each additional generative model. "
             "These small checks verify execution and output handling; they are not benchmark estimates.", "",
             "| Model | Status | Requests | Valid JSON | Valid and correct | Response time | GPU layers |",
             "|---|---|---:|---:|---:|---|---|"]
    for row in rows:
        timing = f"{row['min_s']:.2f}–{row['max_s']:.2f} s" if "min_s" in row else "—"
        layers = row.get("gpu_layers")
        placement = f"{layers['offloaded']}/{layers['total']}" if layers else "—"
        if row.get("cpu_overflow_layers"):
            placement += f", {row['cpu_overflow_layers']} CPU overflow"
        lines.append(f"| {NAMES.get(row['id'], row['id'])} | {row['status']} | {row.get('requests', '—')} | "
                     f"{row.get('valid', '—')} | {row.get('correct', '—')} | {timing} | {placement} |")
    lines.extend(["", "Llama's initial check used a different validation sample and output budget; "
                  "its counts are not directly comparable to the other models.", "",
                  "DeBERTa uses a newly initialized 77-way head. Its forward pass and one training step "
                  "are technical checks, not trained-classifier predictions. Non-reentrant checkpointing "
                  "resolved the first backward-pass error. Native bf16 is unsupported on these GPUs; "
                  "the encoder check used fp32.", "",
                  "Models run sequentially with automatic CPU/GPU memory fitting. "
                  "A layer counted on the GPU can still keep expert weights on the CPU; "
                  "overflow counts identify those partially offloaded layers. Consult each server log. "
                  "Scratch downloads may be evicted for larger models; pinned metadata, checksums and "
                  "responses are retained. The runner downloads missing files again when run with --force.", "",
                  "Full notebook training/pilot/evaluation still require the author's annotations, "
                  "definition review and study configuration. The API reference was not called."])
    for row in rows:
        if row.get("error"):
            lines.extend(["", f"{row['id']}: {row['error']}"])
    (OUTPUT / "all_models.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
