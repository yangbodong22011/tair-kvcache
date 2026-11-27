#!/usr/bin/env python3
"""Measure GetCacheLocation on prefixes persisted by the length benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import requests

from infer import prompts
from launch import LABS, PAGE_SIZE, load_lab

ROOT = Path(__file__).resolve().parent
COMMANDS = ("hgetall", "hget", "hset", "eval_ro", "eval", "phprefixes", "phgetall", "phset")


def page_keys(tokens):
    prior = b""
    keys = []
    for offset in range(0, (len(tokens) - 1) // PAGE_SIZE * PAGE_SIZE, PAGE_SIZE):
        page = tokens[offset:offset + PAGE_SIZE]
        prior = hashlib.sha256(prior + b"".join(token.to_bytes(4, "little") for token in page)).digest()
        keys.append(int.from_bytes(hashlib.sha256(prior.hex().encode()).digest()[:8], "big", signed=True))
    return keys


def redis_stats(lab):
    return lab.valkey("INFO", "commandstats", "stats", "memory")


def entries(text):
    return dict(line.split(":", 1) for line in text.splitlines() if line and not line.startswith("#") and ":" in line)


def delta(before, after):
    before = entries(before)
    after = entries(after)
    observed = {}
    for cmd in COMMANDS:
        key = f"cmdstat_{cmd}"
        first, second = [
            dict(pair.split("=", 1) for pair in data[key].split(",")) if key in data else {}
            for data in (before, after)
        ]
        observed[cmd] = {field: int(second.get(field, 0)) - int(first.get(field, 0))
                         for field in ("calls", "usec", "failed_calls")}
    for key in ("total_net_input_bytes", "total_net_output_bytes"):
        observed[key] = int(after[key]) - int(before[key])
    for key in ("used_memory", "used_memory_dataset", "used_memory_rss"):
        observed[key] = int(after[key])
    return observed


def request(session, lab, instance, keys, trace, expected, offset=0):
    payload = json.dumps({
        "trace_id": trace, "instance_id": instance, "block_keys": keys,
        "query_type": "QT_PREFIX_MATCH", "block_mask": {"offset": offset},
    }, separators=(",", ":")).encode()
    start = time.perf_counter_ns()
    response = session.post(f"http://127.0.0.1:{lab.HTTP}/api/getCacheLocation",
                            data=payload, headers={"Content-Type": "application/json"}, timeout=(5, 60))
    end = time.perf_counter_ns()
    response.raise_for_status()
    result = response.json()
    status = result.get("header", {}).get("status", {}).get("code")
    locations = result.get("locations", [])
    if status != "OK" or len(locations) != expected:
        raise ValueError(f"{trace}: {status}, got {len(locations)} locations, expected {expected}")
    specs = [tuple(sorted(spec["name"] for spec in loc.get("location_specs", ()))) for loc in locations]
    if any(names != ("tp_0", "tp_1") for names in specs):
        raise ValueError(f"{trace}: expected both tensor parallel specs")
    return {"ms": (end - start) / 1e6, "request_bytes": len(payload),
            "response_bytes": len(response.content), "locations": len(locations)}


def run(args):
    root = ROOT / "results" / args.run_id
    out = root / "prefix-rpc"
    out.mkdir()
    labs = {arm: load_lab(arm) for arm in LABS}
    manifests = {arm: json.loads((root / arm / "manifest.json").read_text()) for arm in LABS}
    fixtures = {}
    for length, trial, ids in prompts():
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for arm, manifest in manifests.items():
            expected = next(row["sha256"] for row in manifest["cases"]
                            if (row["input_tokens"], row["trial"]) == (length, trial))
            if digest != expected or not manifest.get("finished_utc"):
                raise ValueError(f"{arm}: incomplete or inconsistent inference evidence for {length}/{trial}")
        fixtures.setdefault(length, []).append(page_keys(ids))
    with requests.Session() as session:
        for length, chains in sorted(fixtures.items()):
            def query(arm, keys, tag, count, offset=0):
                trace = f"{args.run_id}-prefix-{arm}-{length}-{tag}"
                return request(session, labs[arm], manifests[arm]["instance"], keys, trace, count, offset)

            for arm in labs:
                for i in range(4):
                    keys = chains[i % len(chains)]
                    query(arm, keys, f"warm-{i}", len(keys))
            before = {arm: redis_stats(lab) for arm, lab in labs.items()}
            rows = {arm: [] for arm in labs}
            for i in range(args.rounds):
                keys = chains[i % len(chains)]
                order = tuple(labs) if i % 2 == 0 else tuple(reversed(labs))
                for arm in order:
                    row = query(arm, keys, str(i), len(keys))
                    rows[arm].append({"round": i + 1, "trial": i % len(chains) + 1, **row})
            after = {arm: redis_stats(lab) for arm, lab in labs.items()}
            for arm in labs:
                (out / f"{length}-{arm}-before.txt").write_text(before[arm] + "\n")
                (out / f"{length}-{arm}-after.txt").write_text(after[arm] + "\n")

            keys = chains[0]
            split = len(keys) // 2
            gap = keys[:split] + [keys[split] ^ 65536] + keys[split + 1:]
            checks = {arm: {"gap": query(arm, gap, "gap", split),
                            "mask": query(arm, keys, "mask", len(keys) - split, split)}
                      for arm in labs}
            stats = {arm: delta(before[arm], after[arm]) for arm in labs}
            report = {"input_tokens": length, "pages": len(keys), "rounds": args.rounds,
                      "samples": rows, "valkey": stats, "checks": checks, "check_gap_zero_based": split}
            if stats["hash"]["hgetall"]["calls"] != len(keys) * args.rounds:
                raise ValueError(f"{length}: unexpected baseline HGETALL command count")
            if stats["path"]["phprefixes"]["calls"] != args.rounds:
                raise ValueError(f"{length}: unexpected candidate PHPREFIXES command count")
            labs["hash"].save(out / f"{length}.json", report)
            print(f"{length} tokens: {len(keys)} verified locations, {args.rounds} pairs, "
                  f"Path Hash exact fallback calls: {stats['path']['phgetall']['calls']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    cli.add_argument("--rounds", type=int, default=60)
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error("rounds must be positive")
    run(args)
