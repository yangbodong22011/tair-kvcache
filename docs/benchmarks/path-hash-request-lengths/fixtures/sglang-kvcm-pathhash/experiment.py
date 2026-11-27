#!/usr/bin/env python3
"""Single-node SGLang/HiCache + KVCM + Valkey experiment."""

import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import requests

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
DIST = ROOT / "dist"
MODEL = Path(os.getenv("MODEL_PATH", "/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"))
VALKEY, RPC, HTTP, ADMIN_RPC, ADMIN, SGL = (16480, 26581, 26582, 26591, 26592, 30481)
BASE = f"http://127.0.0.1:{SGL}"
PAGE = 64
BACKUP = "sglang:backuped_tokens_total"
PREFETCH = "sglang:prefetched_tokens_total"
SERVICES = ("valkey", "manager", "sglang")
IMAGE = "ghcr.io/alibaba/tair-kvcache-kvcm-dev:2026_09_15_04_41_9b2e152"
CONTAINERS = {name: f"sglang-kvcm-pathhash-{name}" for name in ("valkey", "manager")}


def container_command(name, binary, *, publish=(), network=None):
    argv = ["docker", "run", "--rm", "--name", CONTAINERS[name],
            "-v", f"{ROOT}:{ROOT}", "-w", str(RUN), "--entrypoint", str(binary)]
    if network:
        argv.extend(("--network", network))
    for port in publish:
        argv.extend(("-p", f"127.0.0.1:{port}:{port}"))
    return argv + [IMAGE]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def invoke(*argv):
    return subprocess.check_output(tuple(map(str, argv)), text=True, timeout=20).strip()


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[19] if fields[0] not in ("Z", "X") else None
    except FileNotFoundError:
        return None


def state(name):
    path = RUN / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def live(record):
    return bool(record and record["birth"] and identity(record["pid"]) == record["birth"])


def start(name, argv, ports, ready, timeout=120, env=None):
    old = state(name)
    if live(old):
        if ready():
            return old
        raise RuntimeError(f"{name} is running but its health check failed. See {old['log']}")
    for port in ports:
        deadline = time.monotonic() + 65
        while True:
            try:
                with socket.socket() as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", port))
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
    log = ROOT / "logs" / f"{name}-{time.time_ns()}.log"
    argv = list(map(str, argv))
    with log.open("wb") as output:
        child = subprocess.Popen(argv, cwd=RUN, env=env, stdout=output,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(pid=child.pid, birth=identity(child.pid), argv=argv, log=str(log), ports=ports)
    save(RUN / f"{name}.json", record)
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited with {child.returncode}. See {log}")
        try:
            if ready():
                return record
        except (OSError, ValueError, requests.RequestException, subprocess.CalledProcessError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not become ready. See {log}")


def stop(name):
    record = state(name)
    if not live(record):
        return
    pid = record["pid"]
    if os.getpgid(pid) != pid:
        raise RuntimeError(f"Unexpected process group for {name}")
    if name in CONTAINERS:
        subprocess.run(["docker", "stop", "--time", "15", CONTAINERS[name]], check=True, timeout=25)
    else:
        os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        # Wait for the whole group so old workers release GPU memory and sockets.
        active = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdecimal():
                continue
            try:
                fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
                if int(fields[2]) == pid and fields[0] not in ("Z", "X"):
                    active.append(proc.name)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if not active:
            return
        time.sleep(0.25)
    raise RuntimeError(f"{name} process group {pid} did not stop")


def valkey(*args):
    return invoke(DIST / "valkey-cli", "-h", "127.0.0.1", "-p", VALKEY, *args)


def services():
    data = RUN / "kv-data"
    data.mkdir(exist_ok=True)
    ports = [VALKEY, RPC, HTTP, ADMIN_RPC, ADMIN]
    argv = container_command("valkey", DIST / "valkey-server-container", publish=ports)
    argv.extend(("--bind", "0.0.0.0", "--protected-mode", "no", "--port", VALKEY,
                 "--save", "", "--appendonly", "no", "--dir", RUN))
    start("valkey", argv, ports, lambda: valkey("PING") == "PONG")
    cfg = json.loads((ROOT / "startup.json").read_text())
    cfg["storage_config"]["storage_spec"]["root_path"] = f"{data}/"
    cfg["instance_group"]["cache_config"]["meta_indexer_config"]["meta_storage_backend_config"] = {
        "storage_type": "redis", "storage_uri": f"redis://127.0.0.1:{VALKEY}?path_hash=1", "memory_primary": False}
    save(RUN / "startup.json", cfg)
    common_uri = f"redis://127.0.0.1:{VALKEY}?cluster_name=sglang_kvcm_pathhash"
    config = {
        "kvcm.registry_storage.uri": common_uri,
        "kvcm.coordination.uri": common_uri,
        "kvcm.startup_config": RUN / "startup.json",
        "kvcm.leader_elector.node_id": "baseline",
        "kvcm.leader_elector.lease_ms": 3000,
        "kvcm.leader_elector.loop_interval_ms": 100,
        "kvcm.service.advertised_host": "127.0.0.1",
        "kvcm.service.rpc_port": RPC,
        "kvcm.service.http_port": HTTP,
        "kvcm.service.admin_rpc_port": ADMIN_RPC,
        "kvcm.service.admin_http_port": ADMIN,
        "kvcm.service.io_thread_num": 2,
        "kvcm.service.grpc_max_threads": 4,
        "kvcm.cache_gc.enabled": "false",
        "kvcm.logger.log_level": 3,
        "kvcm.metrics.reporter_type": "local",
    }
    argv = container_command("manager", DIST / "kvcm", network=f"container:{CONTAINERS['valkey']}")
    argv.extend(("-l", ROOT / "logger.conf"))
    for key, value in config.items():
        argv.extend(("-e", f"{key}={value}"))

    def ready():
        response = requests.post(f"http://127.0.0.1:{ADMIN}/api/checkHealth", json={}, timeout=2)
        return response.ok and response.json().get("header", {}).get("status", {}).get("code") == "OK"

    start("manager", argv, [], ready)


def engine(instance, gpu):
    extra = {"backend_name": "kvcm", "module_path": "kv_cache_manager.py_connector.sglang.connector",
             "class_name": "HiCacheKVCM", "instance_group": "default", "instance_id": instance,
             "manager_uri": f"http://127.0.0.1:{HTTP}", "hicache_storage_pass_prefix_keys": True}
    argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL,
            "--host", "127.0.0.1", "--port", SGL, "--tp-size", 1, "--mem-fraction-static", 0.8,
            "--random-seed", 42, "--stream-interval", 1, "--enable-deterministic-inference",
            "--attention-backend", "triton", "--chunked-prefill-size", 4096,
            "--enable-hierarchical-cache", "--hicache-ratio", 1.2, "--page-size", PAGE,
            "--hicache-write-policy", "write_through", "--hicache-io-backend", "direct",
            "--hicache-mem-layout", "page_first_direct", "--enable-cache-report", "--enable-metrics",
            "--hicache-storage-prefetch-policy", "wait_complete", "--hicache-storage-backend", "dynamic",
            "--hicache-storage-backend-extra-config", json.dumps(extra, sort_keys=True)]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1")
    record = start("sglang", argv, [SGL], lambda: requests.get(BASE + "/health", timeout=4).ok,
                   timeout=600, env=env)
    return {**record, "gpu_index": gpu, "connector_config": extra}


def scrape(base=BASE):
    response = requests.get(base + "/metrics", timeout=10)
    response.raise_for_status()
    return response.text


def counter(text, name):
    return sum(float(line.split()[1]) for line in text.splitlines()
               if line.startswith((name + "{", name + " ")))


def generate(session, input_ids, output_tokens, request_id):
    body = {"input_ids": input_ids, "stream": True, "rid": request_id,
            "sampling_params": {"temperature": 0, "max_new_tokens": output_tokens, "ignore_eos": True}}
    started = time.perf_counter()
    first = last = None
    result = None
    events = []
    done = False
    with session.post(BASE + "/generate", json=body, stream=True, timeout=(5, 150)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            payload = line[6:]
            if payload == b"[DONE]":
                done = True
                break
            obj = json.loads(payload)
            if obj.get("output_ids"):
                arrival = time.perf_counter()
                first = arrival if first is None else first
                last = arrival
                result = obj
                events.append({"elapsed_ms": (arrival - started) * 1000,
                               "completion_tokens": obj.get("meta_info", {}).get("completion_tokens")})
    finished = time.perf_counter()
    if not done or result is None:
        raise RuntimeError(f"Incomplete response for {request_id}")
    meta = result["meta_info"]
    if meta["prompt_tokens"] != len(input_ids) or meta["completion_tokens"] != output_tokens:
        raise RuntimeError(f"Unexpected token counts for {request_id}: {meta}")
    decode = last - first
    inter_chunk_ms = [right["elapsed_ms"] - left["elapsed_ms"]
                      for left, right in zip(events, events[1:])]
    return dict(ttft_ms=(first - started) * 1000, e2e_ms=(finished - started) * 1000,
                tpot_ms=decode * 1000 / (output_tokens - 1) if output_tokens > 1 else None,
                output_tokens_per_s=output_tokens / (finished - started),
                decode_tokens_per_s=(output_tokens - 1) / decode if decode > 0 else None,
                cached_fraction=meta["cached_tokens"] / meta["prompt_tokens"],
                inter_chunk_ms=inter_chunk_ms, events=events, response=result)


def resource_sample():
    return {
        "gpu": invoke("nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv"),
        "storage_allocated_bytes": int(invoke("du", "-sB1", RUN / "kv-data").split()[0]),
    }


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(args):
    if args.requests < 1 or args.prompt_tokens < 4 * PAGE or args.output_tokens < 2:
        raise ValueError("Use at least one request, 256 prompt tokens, and two output tokens")
    services()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    if not run_id.isascii() or not all(c.isalnum() or c in "-_" for c in run_id):
        raise ValueError("run-id may contain only ASCII alphanumerics, hyphens and underscores")
    out = ROOT / "results" / run_id
    out.mkdir()
    rng = random.Random(args.seed)
    inputs = [[rng.randrange(1000, 18000) for _ in range(args.prompt_tokens)] for _ in range(args.requests)]
    warmup = [rng.randrange(1000, 18000) for _ in range(args.prompt_tokens)]
    instance = "pathhash-" + run_id
    manifest = dict(run_id=run_id, arguments=vars(args), instance=instance, model=str(MODEL),
                    page_size=PAGE, input_ids_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
                    experiment_sha256=fingerprint(Path(__file__)),
                    startup_sha256=fingerprint(RUN / "startup.json"),
                    model_files={p.name: {"size": p.stat().st_size, "artifact_id": p.resolve().name}
                                 for p in sorted(MODEL.iterdir()) if p.is_file()},
                    resources_before=resource_sample(),
                    builds=json.loads((DIST / "sources.json").read_text()),
                    gpu=invoke("nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv"),
                    processes={name: state(name) for name in ("valkey", "manager")})
    save(out / "manifest.json", manifest)
    save(out / "inputs.json", dict(measured=inputs, warmup=warmup))
    (out / "startup.json").write_bytes((RUN / "startup.json").read_bytes())
    (out / "python-freeze.txt").write_text(invoke(sys.executable, "-m", "pip", "freeze") + "\n")
    (out / "valkey-before.txt").write_text(valkey("INFO") + "\n")
    manager_url = f"http://127.0.0.1:{ADMIN}"
    (out / "manager-before.prom").write_text(scrape(manager_url))
    samples = []
    expected = ((args.prompt_tokens - 1) // PAGE) * PAGE

    def new_engine(stage, session):
        stop("sglang")
        manifest["processes"][stage] = engine(instance, args.gpu)
        save(out / "manifest.json", manifest)
        # A short disjoint warmup avoids prefilling any measured prompt before its phase.
        generate(session, warmup[:PAGE - 1], args.output_tokens, f"{run_id}-{stage}-warmup")

    def run_request(session, phase, index, prompt):
        label = f"{phase}-{index:03d}"
        before = scrape()
        (out / f"{label}-before.prom").write_text(before)
        sample = generate(session, prompt, args.output_tokens, f"{run_id}-{label}")
        sample.update(phase=phase, prompt_index=index)
        meta = sample["response"]["meta_info"]
        details = meta.get("cached_tokens_details") or {}
        for tier in ("device", "host", "storage"):
            sample[f"cached_{tier}_tokens"] = details.get(tier, 0)
        after = scrape()
        if phase == "cold":
            limit = time.monotonic() + args.backup_timeout
            while counter(after, BACKUP) - counter(before, BACKUP) < expected and time.monotonic() < limit:
                time.sleep(0.5)
                after = scrape()
        (out / f"{label}-after.prom").write_text(after)
        sample["external_backup_tokens"] = counter(after, BACKUP) - counter(before, BACKUP)
        sample["external_prefetch_tokens"] = counter(after, PREFETCH) - counter(before, PREFETCH)
        samples.append(sample)
        save(out / "samples.json", samples)
        print(label, round(sample["ttft_ms"], 2), "ms TTFT", details, flush=True)
        if phase == "cold":
            if meta["cached_tokens"] or sample["external_backup_tokens"] < expected:
                raise RuntimeError(f"{label}: cold miss or external write validation failed")
        elif phase == "external":
            if (details.get("storage", 0) < expected or details.get("device", 0)
                    or details.get("host", 0) or sample["external_prefetch_tokens"] < expected):
                raise RuntimeError(f"{label}: external read validation failed: {details}")
        elif details.get("device", 0) + details.get("host", 0) < expected or details.get("storage", 0):
            raise RuntimeError(f"{label}: local hit validation failed: {details}")

    with requests.Session() as session:
        new_engine("cold_engine", session)
        for index, prompt in enumerate(inputs):
            run_request(session, "cold", index, prompt)
    with requests.Session() as session:
        new_engine("read_engine", session)
        for index, prompt in enumerate(inputs):
            run_request(session, "external", index, prompt)
            run_request(session, "local", index, prompt)
    for index in range(len(inputs)):
        token_outputs = [row["response"]["output_ids"] for row in samples if row["prompt_index"] == index]
        if not all(ids == token_outputs[0] for ids in token_outputs):
            raise RuntimeError(f"Output tokens differ across cache phases for prompt {index}")
    summary = {}
    for phase in ("cold", "external", "local"):
        rows = [row for row in samples if row["phase"] == phase]
        summary[phase] = {"n": len(rows)}
        for metric in ("ttft_ms", "e2e_ms", "tpot_ms", "output_tokens_per_s",
                       "decode_tokens_per_s", "cached_fraction", "cached_device_tokens", "cached_host_tokens",
                       "cached_storage_tokens", "external_backup_tokens", "external_prefetch_tokens"):
            values = sorted(row[metric] for row in rows if row[metric] is not None)
            if values:
                summary[phase][metric] = {"mean": statistics.mean(values), "p50": statistics.median(values),
                                          "p95": values[math.ceil(len(values) * 0.95) - 1],
                                          "p99": values[math.ceil(len(values) * 0.99) - 1]}
    (out / "valkey-after.txt").write_text(valkey("INFO") + "\n")
    (out / "manager-after.prom").write_text(scrape(manager_url))
    manifest["resources_after"] = resource_sample()
    manifest["validated"] = True
    save(out / "manifest.json", manifest)
    save(out / "summary.json", summary)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start_parser = sub.add_parser("start")
    bench_parser = sub.add_parser("benchmark")
    for cmd in (start_parser, bench_parser):
        cmd.add_argument("--gpu", type=int, default=0)
    bench_parser.add_argument("--requests", type=int, default=3)
    bench_parser.add_argument("--prompt-tokens", type=int, default=3072)
    bench_parser.add_argument("--output-tokens", type=int, default=32)
    bench_parser.add_argument("--seed", type=int, default=42)
    bench_parser.add_argument("--backup-timeout", type=float, default=60)
    bench_parser.add_argument("--run-id")
    sub.add_parser("stop")
    sub.add_parser("status")
    args = parser.parse_args()
    with (ROOT / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "start":
            services()
            engine("baseline-manual", args.gpu)
        elif args.action == "stop":
            for name in reversed(SERVICES):
                stop(name)
        elif args.action == "status":
            print(json.dumps({name: dict(running=live(state(name)), state=state(name)) for name in SERVICES}, indent=2))
        else:
            benchmark(args)


if __name__ == "__main__":
    main()
