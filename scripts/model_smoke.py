"""Download pinned GGUFs and test the notebook's three conditions on development cases.

Run from the repository root with Python 3.11. Requires requests, jsonschema,
the built llama-server, network access, and access to the configured GPU/cache.
Results are development checks, never Chapter 4 benchmark estimates.
"""
import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import jsonschema
import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/development_smoke"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def download_range(url, start, end, total):
    """Fetch one bounded segment, rejecting redirects/caches with the wrong range."""
    expected = f"bytes {start}-{end}/{total}"
    for attempt in range(4):
        try:
            with requests.get(url + f"?download=true&chunk={start}",
                              headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 180)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise RuntimeError(f"Incorrect download range: {response.headers.get('Content-Range')}; expected {expected}")
                block = response.content
                if len(block) != end - start + 1:
                    raise RuntimeError("Incomplete download range")
                return block
        except (requests.RequestException, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download(model, cache, evict=True, workers=16):
    folder = cache / model["id"]
    folder.mkdir(parents=True, exist_ok=True)
    missing = sum(f["size"] for f in model["files"]
                  if not (folder / f["name"]).exists())
    if shutil.disk_usage(cache).free < missing + 1024**3 and evict:
        # Only remove this script's verified, previously tested scratch downloads.
        for old in sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime):
            summary = OUTPUT / old.name / "summary.json"
            if old != folder and old.is_dir() and summary.exists() and (old / "artifact.json").exists():
                print(f"Evicting tested scratch cache {old.name}; artifact and responses retained", flush=True)
                shutil.rmtree(old)
                if shutil.disk_usage(cache).free >= missing + 1024**3:
                    break
    if shutil.disk_usage(cache).free < missing + 1024**3:
        raise RuntimeError(f"Insufficient cache space for {model['id']}: need {missing / 1e9:.1f} GB")
    for entry in model["files"]:
        path = folder / entry["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size == entry["size"]:
            continue
        partial = path.with_suffix(".part")
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{entry['name']}"
        print(f"Downloading {model['id']}: {entry['name']} ({entry['size'] / 1e9:.2f} GB)", flush=True)
        started = time.monotonic()
        last_report = started
        h = hashlib.sha256()
        count = partial.stat().st_size if partial.exists() else 0
        if count:
            if count > entry["size"]:
                raise RuntimeError("Partial file exceeds expected artifact size")
            with partial.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    h.update(block)
            print(f"  Resuming verified-prefix download at {count / 1e9:.2f} GB", flush=True)
        chunk_size = 64 * 1024**2
        ranges = iter((start, min(start + chunk_size - 1, entry["size"] - 1))
                      for start in range(count, entry["size"], chunk_size))
        # Bound in-flight memory to workers * 64 MiB; append only in file order.
        # A killed download therefore leaves a contiguous resumable prefix.
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab") as stream:
            pending = []
            for _ in range(workers):
                segment = next(ranges, None)
                if segment is not None:
                    pending.append(pool.submit(download_range, url, *segment, entry["size"]))
            while pending:
                block = pending.pop(0).result()
                stream.write(block)
                h.update(block)
                count += len(block)
                if time.monotonic() - last_report >= 30:
                    print(f"  {model['id']}: {count / 1e9:.1f}/{entry['size'] / 1e9:.1f} GB", flush=True)
                    last_report = time.monotonic()
                segment = next(ranges, None)
                if segment is not None:
                    pending.append(pool.submit(download_range, url, *segment, entry["size"]))
        if count != entry["size"] or h.hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Size/checksum mismatch: {entry['name']}")
        partial.replace(path)
        print(f"  Verified {model['id']} in {time.monotonic() - started:.1f}s", flush=True)
    artifact = {**model, "cache_path": str(folder), "verified_at": time.time()}
    save(folder / "artifact.json", artifact)
    save(OUTPUT / model["id"] / "artifact.json", artifact)
    return folder / model["files"][0]["name"]


def gpu_process(pid):
    command = ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    return [line for line in result.stdout.splitlines() if line.split(",")[0].strip() == str(pid)]


def messages_for(prompts, case, condition):
    messages = [{"role": "system", "content": prompts["base"]}]
    if condition == "five_enforced":
        for demo in prompts["demonstrations"]:
            messages.extend([
                {"role": "user", "content": json.dumps({"customer_query": demo["text"]}, ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps({"intent": demo["intent"]})},
            ])
    messages.append({"role": "user", "content": json.dumps({"customer_query": case["text"]}, ensure_ascii=False)})
    return messages


def notebook_validator(schema):
    """Reuse the actual notebook contract, including duplicate-key/finish checks."""
    sys.path.insert(0, str(ROOT))
    import frozen_source
    wanted = {"DuplicateKey", "unique_object", "validate_payload"}
    definitions = []
    for source in frozen_source.cells(ROOT):
        definitions.extend(node for node in ast.parse(source).body
                           if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted)
    assert {node.name for node in definitions} == wanted
    namespace = {"json": json, "jsonschema": jsonschema, "SCHEMA": schema}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "notebook_validator", "exec"), namespace)
    return namespace["validate_payload"]


def test_model(model, weights, config, cases):
    out = OUTPUT / model["id"]
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((ROOT / "data/manifests/prompts.json").read_text())
    grammar = (ROOT / "data/manifests/output_contract.gbnf").read_text()
    validate = notebook_validator(prompts["schema"])
    # Default automatic fit selects GPU/CPU placement with a 2 GiB memory margin.
    # Explicit offload settings can be supplied for exceptionally large models.
    command = [str(ROOT / ".runtime/llama.cpp/build/bin/llama-server"),
               "--model", str(weights), "--ctx-size", str(config["context_length"]),
               "--threads", "8", "--parallel", "1", "--jinja",
               "--fit", "on", "--fit-target", "2048", "--host", "127.0.0.1",
               "--port", "18081", "--verbosity", "4"] + model.get("server_args", [])
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(config["gpu"]))
    base = "http://127.0.0.1:18081"
    records = []
    summary = {"id": model["id"], "purpose": "development smoke test; not benchmark estimates",
               "artifact": model, "command": command, "gpu": config["gpu"],
               "status": "starting", "cases": cases,
               "runtime_commit": subprocess.check_output(
                   ["git", "-C", str(ROOT / ".runtime/llama.cpp"), "rev-parse", "HEAD"], text=True).strip()}
    save(out / "summary.json", summary)
    started = time.monotonic()
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - started < 600:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with status {server.returncode}; inspect {out / 'server.log'}")
                try:
                    if requests.get(base + "/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Model startup exceeded 600 seconds")
            summary["load_s"] = time.monotonic() - started
            summary["gpu_process"] = gpu_process(server.pid)
            properties = requests.get(base + "/props", timeout=30)
            properties.raise_for_status()
            save(out / "properties.json", properties.json())
            print(f"Loaded {model['id']} in {summary['load_s']:.2f}s; GPU process {summary['gpu_process']}", flush=True)
            for condition in ["zs_enforced", "five_enforced", "zs_prompt_only"]:
                for case in cases:
                    messages = messages_for(prompts, case, condition)
                    template_kwargs = model.get("chat_template_kwargs", {})
                    rendered = requests.post(base + "/apply-template",
                                             json={"messages": messages, "chat_template_kwargs": template_kwargs}, timeout=30)
                    rendered.raise_for_status()
                    prompt = rendered.json()["prompt"]
                    tokens = requests.post(base + "/tokenize", json={"content": prompt, "add_special": True}, timeout=30)
                    tokens.raise_for_status()
                    prompt_tokens = len(tokens.json()["tokens"])
                    if prompt_tokens + config["max_tokens"] > config["context_length"]:
                        raise RuntimeError("Prompt plus output budget exceeds context; no truncation allowed")
                    payload = {"messages": messages, "temperature": 0, "seed": 42,
                               "max_tokens": config["max_tokens"], "stream": False,
                               "cache_prompt": False, "reasoning_format": "auto",
                               "chat_template_kwargs": template_kwargs, **model.get("request_options", {})}
                    if condition != "zs_prompt_only":
                        if model.get("enforcement_field", "grammar") == "response_format":
                            payload["response_format"] = {"type": "json_schema", "json_schema": {
                                "name": "banking_intent", "strict": True, "schema": prompts["schema"]}}
                        else:
                            payload["grammar"] = grammar
                    record = {"sample_id": case["sample_id"], "condition": condition,
                              "reference": case["reference"], "prompt_tokens": prompt_tokens,
                              "rendered_prompt": prompt, "request": payload}
                    at = time.monotonic()
                    try:
                        response = requests.post(base + "/v1/chat/completions", json=payload,
                                                 timeout=config["request_timeout_s"])
                        record["elapsed_s"] = time.monotonic() - at
                        record["http_status"] = response.status_code
                        response.raise_for_status()
                        body = response.json()
                        record["response"] = body
                        choice = body["choices"][0]
                        raw = choice["message"].get("content") or ""
                        validation = validate(raw, truncated=choice.get("finish_reason") == "length",
                                              refusal=bool(choice["message"].get("refusal")))
                        record.update(raw=raw, validation=validation,
                                      valid=validation["valid_response"],
                                      correct=validation["valid_response"] and validation["parsed_intent"] == case["reference"])
                        record["outcome"] = "correct" if record["correct"] else "wrong_intent" if record["valid"] else "invalid_output"
                    except requests.RequestException as error:
                        record.update(elapsed_s=time.monotonic() - at, outcome="request_error",
                                      error=str(error), valid=False, correct=False)
                    records.append(record)
                    save(out / "responses.json", records)
                    print(f"{model['id']} {condition} {case['sample_id']}: {record['outcome']}, {record['elapsed_s']:.2f}s", flush=True)
                    # A timeout may leave generation active. Stop this server before more requests.
                    if record["outcome"] == "request_error" and record["elapsed_s"] >= config["request_timeout_s"]:
                        raise TimeoutError("Request timed out; server will be terminated")
            summary.update(status="tested", n_requests=len(records), valid=sum(r["valid"] for r in records),
                           correct=sum(r["correct"] for r in records),
                           elapsed_s=[r["elapsed_s"] for r in records],
                           conditions={c: {"requests": sum(r["condition"] == c for r in records),
                                           "valid": sum(r["condition"] == c and r["valid"] for r in records),
                                           "correct": sum(r["condition"] == c and r["correct"] for r in records)}
                                       for c in ["zs_enforced", "five_enforced", "zs_prompt_only"]})
        except Exception as error:
            summary.update(status="failed", error=f"{type(error).__name__}: {error}", n_requests=len(records))
            print(model["id"], summary["error"], flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            summary["server_stopped"] = server.poll() is not None
            save(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", help="Model IDs; default is all configured GGUF models")
    parser.add_argument("--force", action="store_true", help="Repeat already completed smoke tests")
    parser.add_argument("--cache-dir", type=Path, help="Override the scratch weight cache")
    parser.add_argument("--gpu", type=int, help="Physical GPU index; default is from configuration")
    parser.add_argument("--download-workers", type=int, default=16, choices=range(1, 33),
                        help="Parallel download segments (1–32, default 16)")
    args = parser.parse_args()
    config = json.loads((ROOT / "config/model_smoke.json").read_text())
    if args.gpu is not None:
        config["gpu"] = args.gpu
    cache = (args.cache_dir or Path(config["scratch_cache"])).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    validation = [json.loads(line) for line in (ROOT / "data/validation.jsonl").read_text().splitlines()]
    cases = random.Random(42).sample(validation, 3)
    assert len({c["reference"] for c in cases}) == 3, "Use distinct-class development cases"
    save(OUTPUT / "development_cases.json", cases)
    for model in config["models"]:
        if args.models and model["id"] not in args.models:
            continue
        previous = OUTPUT / model["id"] / "summary.json"
        if not args.force and previous.exists() and json.loads(previous.read_text()).get("status") == "tested":
            print(f"Skipping completed {model['id']}", flush=True)
            continue
        try:
            weights = download(model, cache, workers=args.download_workers)
            result = test_model(model, weights, config, cases)
        except Exception as error:
            result = {"id": model["id"], "status": "failed", "error": f"{type(error).__name__}: {error}"}
            save(previous, result)
            print(model["id"], result["error"], flush=True)
        print("RESULT", json.dumps({k: result[k] for k in ["id", "status", "n_requests", "valid", "correct", "error"] if k in result}), flush=True)


if __name__ == "__main__":
    main()
