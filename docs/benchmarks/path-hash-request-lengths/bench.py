#!/usr/bin/env python3
"""Measure paired SGLang requests against independently redeployed KVCM stacks."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

import requests

from deploy import (ARMS, CHUNK, CONTEXT, GPU, MANAGER_TIMEOUT, PAGE, READ_TIMEOUT, ROOT,
                    engine, parallel, restore_resident_engines, stage_lab,
                    stop_lab, stop_resident_engines, write_json)
from metadata_memory import cli, sizes
from prefix_rpc import delta, page_keys

LENGTHS = (1000, 500000, 10000, 100000)
OUTPUT = 16
SEED = 7619833
RPC_ROUNDS = 24
BACKUP_FAILURE = "sglang:hicache_storage_backup_failed_tokens_total"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def request_ids(length, trial):
    rng = random.Random(SEED + length * 31 + trial)
    return [rng.randrange(2000, 18500) for _ in range(length)]


def generate(lab, session, ids, rid):
    data = json.dumps({"input_ids": ids, "stream": True, "rid": rid, "sampling_params": {
        "temperature": 0, "max_new_tokens": OUTPUT, "ignore_eos": True}}, separators=(",", ":")).encode()
    start = time.perf_counter()
    result = None
    arrivals = []
    ended = False
    with session.post(lab.BASE + "/generate", data=data, headers={"Content-Type": "application/json"},
                      stream=True, timeout=(8, READ_TIMEOUT)) as response:
        if not response.ok:
            raise RuntimeError(f"Generate {response.status_code}: {response.text[:1400]}")
        for line in response.iter_lines(chunk_size=64):
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                ended = True
                break
            result = json.loads(line[6:])
            if result.get("output_ids"):
                arrivals.append((time.perf_counter() - start) * 1000)
    duration = (time.perf_counter() - start) * 1000
    if not ended or not arrivals or result is None:
        raise RuntimeError(f"{rid}: incomplete SSE stream")
    meta = result["meta_info"]
    if meta["prompt_tokens"] != len(ids) or meta["completion_tokens"] != OUTPUT:
        raise RuntimeError(f"{rid}: unexpected prompt/completion token counts {meta}")
    return {"ttft_ms": arrivals[0], "e2e_ms": duration,
            "tpot_ms": (arrivals[-1] - arrivals[0]) / (OUTPUT - 1),
            "output_tokens_per_s": OUTPUT * 1000 / duration, "request_bytes": len(data),
            "arrival_ms": arrivals, "response": result}


def info(lab):
    return lab.valkey("INFO", "commandstats", "stats", "memory", "keyspace")


def manifest_memory(arm, lab, instance):
    if arm == "hash":
        keys = sorted(set(cli(lab, "--scan", "--pattern", f"kvcache:instance_{instance}:cache_*")))
        return {"blocks": len(keys), "metadata_keys": len(keys),
                "metadata_bytes": sum(sizes(lab, keys)) if keys else 0}
    prefix = "kvcm:path:{" + instance.encode().hex() + "}"
    tree, alias = prefix + ":blocks", prefix + ":aliases"
    tree_bytes, alias_bytes = sizes(lab, [tree, alias])
    fields = cli(lab, "HKEYS", alias)
    lengths = cli(lab, lines="".join(f"HSTRLEN {alias} {key}\n" for key in fields))
    if len(lengths) != len(fields):
        raise RuntimeError("Valkey alias field scan changed during measurement")
    return {"blocks": len(fields), "metadata_keys": 2, "metadata_bytes": tree_bytes + alias_bytes,
            "tree_bytes": tree_bytes, "alias_bytes": alias_bytes, "binary_alias_values_bytes": sum(map(int, lengths))}


def collect(arm, lab, prompt, instance, phase, target, directory):
    stamp = f"{arm}-{phase}"
    before = lab.scrape(lab.BASE)
    redis_before = info(lab)
    (directory / f"{stamp}-before.prom").write_text(before)
    timestamp = utc()
    with requests.Session() as session:
        row = generate(lab, session, prompt, f"{instance}-{stamp}")
    after = lab.scrape(lab.BASE)
    wait_started = time.perf_counter()
    failed_before = lab.counter(before, BACKUP_FAILURE)
    if phase == "cold":
        expected = lab.counter(before, lab.BACKUP) + target
        deadline = time.monotonic() + 240
        while (lab.counter(after, lab.BACKUP) < expected
               and lab.counter(after, BACKUP_FAILURE) == failed_before
               and time.monotonic() < deadline):
            time.sleep(.35)
            after = lab.scrape(lab.BASE)
    redis_after = info(lab)
    (directory / f"{stamp}-after.prom").write_text(after)
    (directory / f"{stamp}-valkey.txt").write_text(redis_after + "\n")
    row.update(phase=phase, started_utc=timestamp, finished_utc=utc(),
               backup_tokens=lab.counter(after, lab.BACKUP) - lab.counter(before, lab.BACKUP),
               backup_failed_tokens=lab.counter(after, BACKUP_FAILURE) - failed_before,
               prefetch_tokens=lab.counter(after, lab.PREFETCH) - lab.counter(before, lab.PREFETCH),
               backup_wait_ms=(time.perf_counter() - wait_started) * 1000 if phase == "cold" else None,
               valkey=delta(redis_before, redis_after))
    write_json(directory / f"{stamp}.json", row)
    meta = row["response"]["meta_info"]
    cache = meta.get("cached_tokens_details") or {}
    observed = tuple(cache.get(k, 0) for k in ("device", "host", "storage"))
    desired = {"cold": (0, 0, 0), "l3": (0, 0, target), "gpu": (target, 0, 0)}[phase]
    print(f"{instance} {stamp} TTFT={row['ttft_ms']:.2f}ms cache={observed} "
          f"L3_write={row['backup_tokens']:.0f} L3_read={row['prefetch_tokens']:.0f}", flush=True)
    if observed != desired or meta["cached_tokens"] != sum(desired):
        raise RuntimeError(f"{stamp}: cache tiers {observed}, expected {desired}")
    if phase == "cold" and (row["backup_tokens"] < target or row["backup_failed_tokens"]):
        raise RuntimeError(f"{stamp}: {row['backup_tokens']} backed-up tokens, "
                           f"{row['backup_failed_tokens']} failed, expected {target} backed up")
    if phase == "l3" and (cache.get("storage_backend") != "HiCacheKVCM" or row["prefetch_tokens"] < target):
        raise RuntimeError(f"{stamp}: no verified HiCacheKVCM readback")
    return row


def rpc_measure(labs, prompt, instance, trial, directory):
    keys = page_keys(prompt)
    with requests.Session() as session:
        def call(arm, index):
            lab = labs[arm]
            payload = json.dumps({"trace_id": f"{instance}-{arm}-rpc-{index}", "instance_id": instance,
                                  "block_keys": keys, "query_type": "QT_PREFIX_MATCH",
                                  "block_mask": {"offset": 0}}, separators=(",", ":")).encode()
            t0 = time.perf_counter()
            response = session.post(f"http://127.0.0.1:{lab.HTTP}/api/getCacheLocation",
                                    data=payload, headers={"Content-Type": "application/json"}, timeout=(6, 240))
            elapsed = (time.perf_counter() - t0) * 1000
            response.raise_for_status()
            obj = response.json()
            locations = obj.get("locations", [])
            assert obj["header"]["status"]["code"] == "OK" and len(locations) == len(keys)
            assert all(any(spec["name"] == "tp_0_full" for spec in loc["location_specs"]) for loc in locations)
            return {"ms": elapsed, "request_bytes": len(payload), "response_bytes": len(response.content),
                    "pages": len(locations), "mamba_pages": sum(
                        any(spec["name"] == "tp_0_linear" for spec in loc["location_specs"]) for loc in locations)}
        for arm in ARMS:
            call(arm, "warm")
        before = {arm: info(labs[arm]) for arm in ARMS}
        samples = {arm: [] for arm in ARMS}
        for index in range(1, RPC_ROUNDS + 1):
            order = ARMS if (trial + index) % 2 == 0 else ARMS[::-1]
            for arm in order:
                samples[arm].append(call(arm, index))
        after = {arm: info(labs[arm]) for arm in ARMS}
        for arm in ARMS:
            (directory / f"{arm}-rpc-before.txt").write_text(before[arm] + "\n")
            (directory / f"{arm}-rpc-after.txt").write_text(after[arm] + "\n")
    return {"samples": samples, "valkey": {arm: delta(before[arm], after[arm]) for arm in ARMS}}


def pair(args, model, length, trial, root):
    out = root / f"{length}-trial-{trial:02d}"
    if (out / "summary.json").is_file():
        print(f"Keeping verified pair {out.name}", flush=True)
        return
    if out.exists():
        raise RuntimeError(f"Previous incomplete trial at {out}. Move it aside before starting a new deployment.")
    out.mkdir()
    prompt = request_ids(length, trial)
    target = (length - 1) // PAGE * PAGE
    manager_timeout = MANAGER_TIMEOUT[length]
    instance = f"request-{length}-{trial}"
    labs = {arm: stage_lab(arm, out / arm) for arm in ARMS}
    write_json(out / "case.json", {"length": length, "trial": trial, "target_cache_tokens": target,
                                  "seed": SEED + length * 31 + trial,
                                  "input_ids_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                                  "started_utc": utc(), "instance_id": instance, "gpu": GPU})
    print(f"Deploying fresh pair {out.name}", flush=True)

    def deploy(arm):
        lab = labs[arm]
        t0 = time.perf_counter()
        lab.services()
        services_ms = (time.perf_counter() - t0) * 1000
        keys = sorted(cli(lab, "--scan"))
        if any(k.startswith(("kvcache:instance_", "kvcm:path:")) for k in keys):
            raise RuntimeError(f"{arm}: fresh Valkey was not empty of cache blocks {keys}")
        assert not any((lab.RUN / "kv-data").iterdir())
        (out / f"{arm}-empty-valkey.txt").write_text(info(lab) + "\n")
        boot = engine(lab, instance, GPU[arm], model, manager_timeout)
        write_json(out / f"{arm}-boot.json", {"empty_keys": keys, "services_ms": services_ms, "cold_boot": boot})
        return boot

    try:
        boots = parallel(deploy)
        print(f"{out.name} ready; generating {length} input tokens on both GPUs.", flush=True)
        cold = parallel(lambda arm: collect(arm, labs[arm], prompt, instance, "cold", target, out))
        parallel(lambda arm: labs[arm].stop("sglang"))
        restarted = parallel(lambda arm: engine(labs[arm], instance, GPU[arm], model, manager_timeout))
        assert all(boots[arm]["pid"] != restarted[arm]["pid"] for arm in ARMS)
        write_json(out / "restart.json", restarted)

        # Sequential L3 reads keep host storage traffic from the two models from overlapping.
        order = ARMS if trial % 2 else ARMS[::-1]
        l3, hot = {}, {}
        for arm in order:
            l3[arm] = collect(arm, labs[arm], prompt, instance, "l3", target, out)
            hot[arm] = collect(arm, labs[arm], prompt, instance, "gpu", target, out)
        parallel(lambda arm: labs[arm].stop("sglang"))
        rpc = rpc_measure(labs, prompt, instance, trial, out)
        write_json(out / "rpc.json", rpc)
        resource = parallel(lambda arm: manifest_memory(arm, labs[arm], instance))
        agreement = {label: rows["hash"]["response"]["output_ids"] == rows["path"]["response"]["output_ids"]
                     for label, rows in (("cold", cold), ("l3", l3), ("gpu", hot))}
        write_json(out / "summary.json", {"length": length, "trial": trial, "pages": target // PAGE,
                                         "output_agreement": agreement, "memory": resource,
                                         "completed_utc": utc()})
        print(f"Verified {out.name} with independent cold deployments and {RPC_ROUNDS} RPC pairs.", flush=True)
    finally:
        parallel(lambda arm: stop_lab(labs[arm]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9-]+", args.run_id):
        parser.error("Use only ASCII letters, digits and hyphens in the run ID")
    if args.trials < 1 or len(set(args.lengths)) != len(args.lengths) or not all(x in LENGTHS for x in args.lengths):
        parser.error("Expected unique supported lengths and a positive repetition count")
    root = ROOT / "results" / args.run_id
    root.mkdir(parents=True, exist_ok=True)
    model = json.loads((ROOT / "model.json").read_text())
    with (ROOT / "deployment.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {"model": model, "context": CONTEXT, "page_size": PAGE, "prefill_chunk": CHUNK,
                  "output_tokens": OUTPUT, "lengths": list(args.lengths), "trials": args.trials,
                  "rpc_rounds": RPC_ROUNDS, "seed": SEED,
                  "manager_request_timeout_seconds": {str(length): MANAGER_TIMEOUT[length] for length in args.lengths}}
        config_path = root / "configuration.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise RuntimeError("Run configuration changed. Use a new run ID.")
        write_json(config_path, config)
        stop_resident_engines()
        for trial in range(1, args.trials + 1):
            for length in args.lengths:
                pair(args, model, length, trial, root)
        if args.restore:
            restored = restore_resident_engines()
            print("Restored regular local engines:", {arm: r["pid"] for arm, r in restored.items()}, flush=True)


if __name__ == "__main__":
    main()
