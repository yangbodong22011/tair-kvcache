#!/usr/bin/env python3
"""Read Valkey MEMORY USAGE for each length-test instance."""
import argparse
import json
from pathlib import Path
import subprocess

from launch import LABS, load_lab

ROOT = Path(__file__).resolve().parent


def cli(lab, *args, lines=None):
    return subprocess.run(
        [str(lab.DIST / "valkey-cli"), "--raw", "-h", "127.0.0.1", "-p", str(lab.VALKEY), *args],
        input=lines, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60, check=True,
    ).stdout.splitlines()


def sizes(lab, keys):
    rows = cli(lab, lines="".join(f"MEMORY USAGE {key} SAMPLES 0\n" for key in keys))
    if len(rows) != len(keys) or not all(row.isdecimal() for row in rows):
        raise ValueError("Unexpected or incomplete response from MEMORY USAGE")
    return list(map(int, rows))


def measure(run_id):
    root = ROOT / "results" / run_id
    labs = {arm: load_lab(arm) for arm in LABS}
    result = {}
    for arm, lab in labs.items():
        manifest = json.loads((root / arm / "manifest.json").read_text())
        instance = manifest["instance"]
        if arm == "hash":
            keys = sorted(set(cli(lab, "--scan", "--pattern", f"kvcache:instance_{instance}:cache_*")))
            usage = sizes(lab, keys)
            result[arm] = {"objects": len(keys), "estimated_bytes": sum(usage)}
        else:
            prefix = "kvcm:path:{" + instance.encode().hex() + "}"
            tree, aliases = [f"{prefix}:{part}" for part in ("blocks", "aliases")]
            tree_bytes, alias_bytes = sizes(lab, [tree, aliases])
            ids = cli(lab, "HKEYS", aliases)
            rows = cli(lab, lines="".join(f"HSTRLEN {aliases} {block}\n" for block in ids))
            if len(rows) != len(ids) or not all(row.isdecimal() and int(row) > 0 for row in rows):
                raise ValueError("Unexpected or incomplete response from HSTRLEN")
            result[arm] = {"objects": 2, "estimated_bytes": tree_bytes + alias_bytes,
                           "tree_bytes": tree_bytes, "alias_bytes": alias_bytes,
                           "alias_fields": len(ids), "raw_alias_value_bytes": sum(map(int, rows))}
    labs["hash"].save(root / "metadata-memory.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    measure(parser.parse_args().run_id)
