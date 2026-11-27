#!/usr/bin/env python3
"""Run the original and Path Hash engines with the same long-context configuration."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import requests

LAB_PARENT = Path(os.environ.get("KVCM_LAB_PARENT", "/root/agent-tasks"))
LABS = {
    "hash": "sglang-kvcm-baseline",
    "path": "sglang-kvcm-pathhash",
}
CONTEXT = 131072
PAGE_SIZE = 64
MODEL_OVERRIDE = {
    "max_position_embeddings": CONTEXT,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768,
    },
}


def load_lab(arm):
    path = LAB_PARENT / LABS[arm] / "experiment.py"
    spec = importlib.util.spec_from_file_location(f"experiment_{arm}", path)
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    return lab


def engine(lab, instance, gpus="0,1"):
    extra = {
        "backend_name": "kvcm",
        "module_path": "kv_cache_manager.py_connector.sglang.connector",
        "class_name": "HiCacheKVCM",
        "instance_group": "default",
        "instance_id": instance,
        "manager_uri": f"http://127.0.0.1:{lab.HTTP}",
        "hicache_storage_pass_prefix_keys": True,
    }
    argv = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", str(lab.MODEL),
        "--host", "127.0.0.1", "--port", str(lab.SGL), "--tp-size", "2",
        "--context-length", str(CONTEXT), "--json-model-override-args", json.dumps(MODEL_OVERRIDE),
        "--mem-fraction-static", "0.8", "--random-seed", "42", "--stream-interval", "1",
        "--enable-deterministic-inference", "--attention-backend", "triton",
        "--chunked-prefill-size", "4096", "--disable-prefill-cuda-graph", "--disable-custom-all-reduce",
        "--enable-hierarchical-cache", "--hicache-size", "8", "--page-size", str(PAGE_SIZE),
        "--hicache-write-policy", "write_through", "--hicache-io-backend", "direct",
        "--hicache-mem-layout", "page_first_direct", "--enable-cache-report", "--enable-metrics",
        "--hicache-storage-prefetch-policy", "wait_complete", "--hicache-storage-backend", "dynamic",
        "--hicache-storage-backend-extra-config", json.dumps(extra, sort_keys=True),
    ]
    current = lab.state("sglang")
    if lab.live(current) and current["argv"] != argv:
        raise RuntimeError(f"Port {lab.SGL} holds another engine. Stop it explicitly first.")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpus, CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1",
               PYTHONUNBUFFERED="1")
    record = lab.start("sglang", argv, [lab.SGL], lambda: requests.get(lab.BASE + "/health", timeout=4).ok,
                       timeout=420, env=env)
    return {**record, "gpu_selection": gpus, "connector_config": extra}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=LABS)
    cli.add_argument("instance")
    cli.add_argument("--gpus", default="0,1")
    cli.add_argument("--stop-previous-lab-engine", action="store_true")
    args = cli.parse_args()
    if args.stop_previous_lab_engine:
        for arm in LABS:
            load_lab(arm).stop("sglang")
    print(json.dumps(engine(load_lab(args.arm), args.instance, args.gpus), indent=2), flush=True)
