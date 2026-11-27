#!/usr/bin/env python3
"""Replay true 1k, 10k and 100k-token prompts against both KVCM configurations."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import requests

from launch import LABS, MODEL_OVERRIDE, PAGE_SIZE, engine, load_lab

ROOT = Path(__file__).resolve().parent
SCHEDULE = (100000, 10000, 1000, 100000, 10000, 1000, 10000, 1000)
OUTPUT_TOKENS = 32
SEED = 20261127


def prompts():
    rng = random.Random(SEED)
    next_trial = {}
    for length in SCHEDULE:
        trial = next_trial.get(length, 0) + 1
        next_trial[length] = trial
        yield length, trial, [rng.randrange(1000, 18000) for _ in range(length)]


def validate(lab, result, phase, matched_tokens):
    meta = result["response"]["meta_info"]
    details = meta.get("cached_tokens_details") or {}
    counts = tuple(details.get(tier, 0) for tier in ("device", "host", "storage"))
    wanted = {"cold": (0, 0, 0), "external": (0, 0, matched_tokens),
              "local": (matched_tokens, 0, 0)}[phase]
    if counts != wanted or meta.get("cached_tokens") != sum(wanted):
        return f"{phase}: got {counts} tier tokens and {meta.get('cached_tokens')} total, expected {wanted}"
    if phase == "external" and details.get("storage_backend") != "HiCacheKVCM":
        return f"{phase}: storage backend {details.get('storage_backend')}"
    if phase == "external" and result["external_prefetch_tokens"] < matched_tokens:
        return f"{phase}: prefetch counter only recorded {result['external_prefetch_tokens']}"
    if phase == "cold" and result["external_backup_tokens"] < matched_tokens:
        return f"{phase}: only {result['external_backup_tokens']} tokens verified in KVCM"
    return None


def collect(lab, out, session, instance, phase, length, trial, ids):
    label = f"{phase}-{length}-{trial}"
    before = lab.scrape()
    matched_tokens = ((length - 1) // PAGE_SIZE) * PAGE_SIZE
    (out / f"{label}-before.prom").write_text(before)
    t0 = time.perf_counter()
    result = lab.generate(session, ids, OUTPUT_TOKENS, f"{instance}-{label}")
    mark = time.perf_counter()
    after = lab.scrape()
    if phase == "cold":
        expected_persisted = ((length + OUTPUT_TOKENS - 1) // PAGE_SIZE) * PAGE_SIZE
        initial = lab.counter(before, lab.BACKUP)
        until = time.monotonic() + 240
        while lab.counter(after, lab.BACKUP) - initial < expected_persisted and time.monotonic() < until:
            time.sleep(.25)
            after = lab.scrape()
    (out / f"{label}-after.prom").write_text(after)
    result.update(
        phase=phase, input_tokens=length, trial=trial, expected_cache_tokens=matched_tokens,
        external_backup_tokens=lab.counter(after, lab.BACKUP) - lab.counter(before, lab.BACKUP),
        external_prefetch_tokens=lab.counter(after, lab.PREFETCH) - lab.counter(before, lab.PREFETCH),
        response_to_backup_observed_ms=(time.perf_counter() - mark) * 1000 if phase == "cold" else None,
        request_to_backup_observed_ms=(time.perf_counter() - t0) * 1000 if phase == "cold" else None,
    )
    result["validation_error"] = validate(lab, result, phase, matched_tokens)
    lab.save(out / f"{label}.json", result)
    meta = result["response"]["meta_info"]
    print(f"{label} TTFT={result['ttft_ms']:.2f}ms E2E={result['e2e_ms']:.2f}ms "
          f"tiers={meta.get('cached_tokens_details')} "
          f"backup={result['external_backup_tokens']:.0f} prefetch={result['external_prefetch_tokens']:.0f}",
          flush=True)
    if result["validation_error"]:
        raise RuntimeError(f"{label}: {result['validation_error']}")


def run(args):
    lab = load_lab(args.arm)
    lab.services()
    instance = f"{args.run_id}-{args.arm}"
    out = ROOT / "results" / args.run_id / args.arm
    out.mkdir(parents=True, exist_ok=True)
    manifests = out / "manifest.json"
    cases = list(prompts())
    if args.stage in ("all", "cold") and list(out.glob("cold-*.json")):
        raise ValueError(f"{out} already has cold samples. Use a new run ID for a fresh namespace.")
    if args.stage == "read":
        for length, trial, _ in cases:
            saved = json.loads((out / f"cold-{length}-{trial}.json").read_text())
            if saved["validation_error"]:
                raise ValueError(f"Cold sample {length}/{trial} failed verification.")

    manifest = json.loads(manifests.read_text()) if manifests.exists() else {
        "run_id": args.run_id, "arm": args.arm, "instance": instance, "seed": SEED,
        "started_utc": datetime.now(timezone.utc).isoformat(), "page_size": PAGE_SIZE,
        "output_tokens": OUTPUT_TOKENS, "model_path": str(lab.MODEL),
        "model_override": MODEL_OVERRIDE, "engine_starts": {},
        "builds": json.loads((lab.DIST / "sources.json").read_text()),
        "gpu": lab.invoke("nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"),
        "cases": [{"input_tokens": length, "trial": trial,
                   "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
                  for length, trial, ids in cases],
    }
    (out / "startup.json").write_bytes((lab.RUN / "startup.json").read_bytes())
    (out / "valkey-before.txt").write_text(lab.valkey("INFO") + "\n")

    def start(stage, session):
        if stage == "read":
            lab.stop("sglang")
        print(f"{args.arm} {stage} engine", flush=True)
        manifest["engine_starts"][stage] = engine(lab, instance, args.gpus)
        lab.save(manifests, manifest)
        info = session.get(lab.BASE + "/server_info", timeout=10)
        info.raise_for_status()
        lab.save(out / f"{stage}-server-info.json", info.json())
        rng = random.Random(SEED + (1 if stage == "cold" else 2))
        warmup = [rng.randrange(1000, 18000) for _ in range(PAGE_SIZE - OUTPUT_TOKENS)]
        lab.generate(session, warmup, OUTPUT_TOKENS, f"{instance}-{stage}-warmup")

    if args.stage in ("all", "cold"):
        with requests.Session() as session:
            start("cold", session)
            for length, trial, ids in cases:
                collect(lab, out, session, instance, "cold", length, trial, ids)
    if args.stage in ("all", "read"):
        with requests.Session() as session:
            start("read", session)
            for length, trial, ids in cases:
                collect(lab, out, session, instance, "external", length, trial, ids)
                collect(lab, out, session, instance, "local", length, trial, ids)
        results = {}
        for length, trial, _ in cases:
            rows = [json.loads((out / f"{phase}-{length}-{trial}.json").read_text())
                    for phase in ("cold", "external", "local")]
            results[f"{length}-{trial}"] = all(
                row["response"]["output_ids"] == rows[0]["response"]["output_ids"] for row in rows
            )
        manifest["output_agreement_within_arm"] = results
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        lab.save(manifests, manifest)
    (out / "valkey-after.txt").write_text(lab.valkey("INFO") + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=LABS)
    cli.add_argument("run_id")
    cli.add_argument("--stage", choices=("all", "cold", "read"), default="all")
    cli.add_argument("--gpus", default="0,1")
    options = cli.parse_args()
    if not options.run_id.isascii() or not options.run_id or not all(
        ch.isalnum() or ch in "-_" for ch in options.run_id
    ):
        cli.error("run_id must contain ASCII letters, numbers, underscores or hyphens")
    run(options)
