#!/usr/bin/env python3
"""Start isolated copies of the tested Hash and Path Hash deployments."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
LAB_PARENT = Path(os.environ.get("KVCM_LAB_PARENT", "/root/agent-tasks"))
shared_helpers = ROOT / "helpers"
if not shared_helpers.is_dir():
    shared_helpers = LAB_PARENT / "sglang-kvcm-length"
sys.path.insert(0, str(shared_helpers))
from launch import load_lab

ARMS = ("hash", "path")
GPU = {"hash": 0, "path": 1}
PORTS = {"hash": (17479, 27481, 27482, 27491, 27492, 31480),
         "path": (17480, 27581, 27582, 27591, 27592, 31481)}
PAGE = 64
CONTEXT = 524288
CHUNK = 8192
READ_TIMEOUT = 2700
MANAGER_TIMEOUT = {1000: 1.0, 10000: 1.0, 100000: 1.0, 500000: 15.0}


def parallel(fn):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(ARMS, pool.map(fn, ARMS)))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def stage_lab(arm, root):
    lab = load_lab(arm)
    artifact_dir = lab.DIST
    root.mkdir(parents=True)
    shutil.copyfile(lab.ROOT / "startup.json", root / "startup.json")
    shutil.copyfile(lab.ROOT / "logger.conf", root / "logger.conf")
    lab.ROOT, lab.RUN, lab.DIST = root, root / "run", root / "dist"
    for directory in (lab.RUN, lab.DIST, root / "logs"):
        directory.mkdir()
    for name in ("kvcm", "valkey-cli", "valkey-server-container"):
        os.link((artifact_dir / name).resolve(), lab.DIST / name)
    shutil.copyfile(artifact_dir / "sources.json", lab.DIST / "sources.json")
    lab.VALKEY, lab.RPC, lab.HTTP, lab.ADMIN_RPC, lab.ADMIN, lab.SGL = PORTS[arm]
    lab.BASE = f"http://127.0.0.1:{lab.SGL}"
    instance_tag = hashlib.sha256(os.fsencode(root)).hexdigest()[:10]
    lab.CONTAINERS = {srv: f"kvcm-length-{instance_tag}-{arm}-{srv}" for srv in ("valkey", "manager")}
    return lab


def engine(lab, instance, gpu, model, manager_timeout):
    model_path = Path(model["snapshot"])
    cfg = json.loads((model_path / "config.json").read_text())
    rope = cfg["text_config"]["rope_parameters"].copy()
    rope.update(rope_type="yarn", factor=2.0, original_max_position_embeddings=262144)
    model_override = {"text_config": {"rope_parameters": rope}}
    extra = {
        "backend_name": "kvcm", "module_path": "kv_cache_manager.py_connector.sglang.connector",
        "class_name": "HiCacheKVCM", "instance_group": "default",
        "instance_id": instance, "manager_uri": f"http://127.0.0.1:{lab.HTTP}",
        "hicache_storage_pass_prefix_keys": True,
        "request_timeout_seconds": manager_timeout,
    }
    argv = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", str(model_path),
        "--host", "127.0.0.1", "--port", str(lab.SGL), "--tp-size", "1",
        "--context-length", str(CONTEXT), "--json-model-override-args", json.dumps(model_override),
        "--max-total-tokens", str(CONTEXT), "--max-running-requests", "2",
        "--mem-fraction-static", "0.82", "--max-mamba-cache-size", "160",
        "--mamba-radix-cache-strategy", "extra_buffer", "--hybrid-cache-checkpoints-level", "3",
        "--mamba-track-interval", "64", "--linear-attn-backend", "triton",
        "--attention-backend", "triton", "--chunked-prefill-size", str(CHUNK),
        "--disable-prefill-cuda-graph", "--stream-interval", "1", "--random-seed", "42",
        "--enable-hierarchical-cache", "--hicache-size", "12", "--page-size", str(PAGE),
        "--hicache-write-policy", "write_through", "--hicache-io-backend", "direct",
        "--hicache-mem-layout", "page_first_direct", "--enable-cache-report", "--enable-metrics",
        "--hicache-storage-prefetch-policy", "wait_complete", "--hicache-storage-backend", "dynamic",
        "--hicache-storage-backend-extra-config", json.dumps(extra, sort_keys=True),
    ]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               HF_HUB_OFFLINE="1", SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1",
               PYTHONUNBUFFERED="1")
    start = time.perf_counter()
    record = lab.start("sglang", argv, [lab.SGL], lambda: requests.get(lab.BASE + "/health", timeout=5).ok,
                       timeout=450, env=env)
    info = requests.get(lab.BASE + "/server_info", timeout=15)
    info.raise_for_status()
    verified = info.json()
    if verified["max_req_input_len"] < 500000 or verified["tp_size"] != 1 or verified["page_size"] != PAGE:
        raise RuntimeError(f"Unsupported input limit or cache setup at {lab.BASE}")
    startup_ms = (time.perf_counter() - start) * 1000
    gpu_rows = csv.reader(lab.invoke("nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader").splitlines())
    devices = {uid.strip(): int(index) for index, uid in gpu_rows}
    apps = csv.reader(lab.invoke("nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                 "--format=csv,noheader").splitlines())
    ranks = {devices[uid.strip()] for uid, pid in apps if os.getpgid(int(pid)) == record["pid"]}
    if ranks != {gpu}:
        raise RuntimeError(f"SGLang process group {record['pid']} uses {ranks}, expected GPU {gpu}")
    return {**record, "startup_ms": startup_ms, "gpu": gpu, "runtime": verified}


def stop_lab(lab):
    for service in lab.SERVICES[::-1]:
        lab.stop(service)


def stop_resident_engines():
    parallel(lambda arm: load_lab(arm).stop("sglang"))


def restore_resident_engines():
    def restore(arm):
        lab = load_lab(arm)
        instance = "baseline-baseline-03" if arm == "hash" else "pathhash-path-03"
        return lab.engine(instance, GPU[arm])
    return parallel(restore)
