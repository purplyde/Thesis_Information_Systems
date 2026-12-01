"""Verify DeBERTa-v3-large loading, GPU inference and one development training step.

The 77-way head is newly initialized. This is a runtime check, not a trained
classifier, accuracy measurement, or a replacement for the notebook's training.
Run with ma_env/bin/python from the repository root.
"""
import importlib.metadata
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "models/huggingface"))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "runs/development_smoke/encoder"
    output.mkdir(parents=True, exist_ok=True)
    availability = json.loads((root / "runs/development_smoke/model_availability.json").read_text())
    artifact = next(m for m in availability if m["repo"] == "microsoft/deberta-v3-large")
    assert torch.cuda.is_available(), "CUDA must be available for this test"
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cases = [json.loads(line) for line in (root / "data/train.jsonl").read_text().splitlines()][:2]
    labels = json.loads((root / "data/raw/banking77/categories.json").read_text())
    summary = {
        "id": "encoder", "purpose": "runtime smoke test; newly initialized classifier head; no accuracy claims",
        "artifact": artifact, "python": os.sys.version,
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "sentencepiece", "huggingface-hub"]},
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "bf16_native_supported": torch.cuda.is_bf16_supported(including_emulation=False),
        "bf16_emulation_supported": torch.cuda.is_bf16_supported(),
        "precision": "fp32", "status": "starting",
    }
    at = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(artifact["repo"], revision=artifact["revision"], use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            artifact["repo"], revision=artifact["revision"], num_labels=77).to("cuda")
        summary["load_and_download_s"] = time.monotonic() - at
        print("DeBERTa loaded", summary["device"], "bf16_native_supported", summary["bf16_native_supported"], flush=True)
        batch = tokenizer([c["text"] for c in cases], padding=True, truncation=False, return_tensors="pt").to("cuda")
        assert batch["input_ids"].shape[1] <= 256
        model.eval()
        at = time.monotonic()
        with torch.inference_mode():
            logits = model(**batch).logits
        torch.cuda.synchronize()
        summary.update(forward_s=time.monotonic() - at, logits_shape=list(logits.shape),
                       logits_finite=bool(torch.isfinite(logits).all()))
        assert summary["logits_shape"] == [2, 77] and summary["logits_finite"]
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = torch.tensor([labels.index(c["reference"]) for c in cases], device="cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        at = time.monotonic()
        loss = model(**batch, labels=targets).loss
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        summary.update(status="tested", training_step_s=time.monotonic() - at,
                       loss=float(loss.detach()), gradients_finite=True,
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1024**2,
                       n_examples=2, checkpoints_saved=False)
        print("Forward pass and training step passed", flush=True)
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
