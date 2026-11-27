#!/usr/bin/env python3
"""Render and audit the four request-length KVCM comparison."""
import argparse
from hashlib import sha256
from html import escape
import json
from math import ceil
from pathlib import Path
import random
from statistics import median

ROOT = Path(__file__).resolve().parent
OUTPUT_NAME = "kvcm-pathhash-request-lengths.html"
LENGTHS = {1000: "1k", 10000: "10k", 100000: "100k", 500000: "500k"}
ARMS = ("hash", "path")
PHASES = {"cold": "冷请求", "l3": "重启后 L3", "gpu": "GPU 热命中"}
METRICS = ("ttft_ms", "e2e_ms", "tpot_ms", "output_tokens_per_s")
BACKUP_FAILURE = "sglang:hicache_storage_backup_failed_tokens_total"


def load(path):
    return json.loads(path.read_text())


def table(headers, rows, label):
    head = "".join(f"<th scope='col'>{escape(value)}</th>" for value in headers)
    body = "".join("<tr>" + "".join(
        f"<th scope='row'>{escape(str(value))}</th>" if i == 0 else f"<td>{escape(str(value))}</td>"
        for i, value in enumerate(row)) + "</tr>" for row in rows)
    return f"<div class='scroll'><table aria-label='{escape(label)}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def number(value, digits=2):
    return f"{value:,.{digits}f}"


def compare(before, after, digits=2):
    delta = f"（{(after / before - 1) * 100:+.1f}%）" if before else ""
    return f"{number(before, digits)} → {number(after, digits)}{delta}"


def percentile(samples, quantile):
    ordered = sorted(samples)
    return ordered[ceil(quantile * len(ordered)) - 1]


def audit(result_root):
    config = load(result_root / "configuration.json")
    assert set(config["lengths"]) == set(LENGTHS) and config["trials"] >= 1
    assert config["context"] >= 500016 and config["page_size"] == 64
    manager_timeouts = config["manager_request_timeout_seconds"]
    assert set(manager_timeouts) == {str(length) for length in LENGTHS}
    rows = []
    deployment_processes = set()
    storage_roots = set()
    for length in LENGTHS:
        for trial in range(1, config["trials"] + 1):
            root = result_root / f"{length}-trial-{trial:02d}"
            case, summary, restart = (load(root / (name + ".json")) for name in ("case", "summary", "restart"))
            assert case["length"] == summary["length"] == length and case["trial"] == summary["trial"] == trial
            assert summary["completed_utc"]
            seed = config["seed"] + length * 31 + trial
            assert case["seed"] == seed
            rng = random.Random(seed)
            ids = [rng.randrange(2000, 18500) for _ in range(length)]
            assert completion_hash(ids) == case["input_ids_sha256"]
            target = case["target_cache_tokens"]
            assert target == ((length - 1) // config["page_size"]) * config["page_size"]
            assert summary["pages"] == target // config["page_size"]
            rpc = load(root / "rpc.json")
            record = {"case": case, "metrics": {}, "prefix_rpc": rpc, "memory": summary["memory"],
                      "output_agreement": summary["output_agreement"], "completed_utc": summary["completed_utc"],
                      "deployments": {}}
            for arm in ARMS:
                boot = load(root / f"{arm}-boot.json")
                assert boot["empty_keys"] and not any(k.startswith(("kvcache:instance_", "kvcm:path:"))
                                                     for k in boot["empty_keys"])
                assert boot["cold_boot"]["pid"] != restart[arm]["pid"]
                runtime_dir = root / arm / "run"
                service_pids = {}
                for service in ("valkey", "manager"):
                    proc = load(runtime_dir / f"{service}.json")
                    identity = (proc["pid"], proc["birth"])
                    assert identity not in deployment_processes
                    deployment_processes.add(identity)
                    service_pids[service] = proc["pid"]
                startup = load(runtime_dir / "startup.json")
                storage = startup["storage_config"]["storage_spec"]["root_path"]
                assert storage not in storage_roots and storage.rstrip("/").endswith(f"/{root.name}/{arm}/run/kv-data")
                storage_roots.add(storage)
                uri = startup["instance_group"]["cache_config"]["meta_indexer_config"]["meta_storage_backend_config"]["storage_uri"]
                assert ("path_hash=1" in uri) == (arm == "path")
                record["deployments"][arm] = {
                    "control_plane_pids": service_pids, "initial_sglang_pid": boot["cold_boot"]["pid"],
                    "restarted_sglang_pid": restart[arm]["pid"], "initial_valkey_keys": boot["empty_keys"],
                    "input_limit": boot["cold_boot"]["runtime"]["max_req_input_len"],
                    "gpu": boot["cold_boot"]["gpu"], "meta_storage_uri": uri,
                    "manager_request_timeout_seconds": manager_timeouts[str(length)],
                }
                for stage in (boot["cold_boot"], restart[arm]):
                    assert stage["runtime"]["tp_size"] == 1 and stage["runtime"]["max_req_input_len"] >= 500000
                    assert stage["gpu"] == case["gpu"][arm]
                    assert stage["runtime"]["context_length"] == config["context"]
                    assert stage["runtime"]["model_path"] == config["model"]["snapshot"]
                    extra_index = stage["argv"].index("--hicache-storage-backend-extra-config") + 1
                    extra = json.loads(stage["argv"][extra_index])
                    assert extra.get("request_timeout_seconds", 1.0) == manager_timeouts[str(length)]
                metrics = {}
                for phase in PHASES:
                    sample = load(root / f"{arm}-{phase}.json")
                    meta = sample["response"]["meta_info"]
                    assert sample["phase"] == phase and meta["prompt_tokens"] == length
                    assert meta["completion_tokens"] == config["output_tokens"]
                    tiers = meta.get("cached_tokens_details") or {}
                    observed = tuple(tiers.get(x, 0) for x in ("device", "host", "storage"))
                    assert observed == {"cold": (0, 0, 0), "l3": (0, 0, target), "gpu": (target, 0, 0)}[phase]
                    if phase == "l3":
                        assert tiers["storage_backend"] == "HiCacheKVCM" and sample["prefetch_tokens"] >= target
                    if phase == "cold":
                        assert sample["backup_tokens"] >= target
                        baseline = prometheus_counter(root / f"{arm}-cold-before.prom", BACKUP_FAILURE)
                        settled = prometheus_counter(root / f"{arm}-cold-after.prom", BACKUP_FAILURE)
                        assert settled == baseline
                    metrics[phase] = {k: v for k, v in sample.items() if k != "response"}
                    if phase == "cold":
                        metrics[phase]["backup_failed_tokens"] = settled - baseline
                    metrics[phase]["cache_tiers"] = tiers
                    metrics[phase]["completion_sha256"] = completion_hash(sample["response"]["output_ids"])
                    if phase == "l3":
                        loaded = (
                            mamba_load_counter(root / f"{arm}-l3-after.prom")
                            - mamba_load_counter(root / f"{arm}-l3-before.prom")
                        )
                        assert loaded > 0
                        metrics[phase]["mamba_load_back_delta"] = loaded
                metrics["startup_ms"] = boot["cold_boot"]["startup_ms"] + boot["services_ms"]
                metrics["restart_ms"] = restart[arm]["startup_ms"]
                record["metrics"][arm] = metrics
                entries = rpc["samples"][arm]
                assert len(entries) == config["rpc_rounds"]
                assert all(sample["pages"] == summary["pages"] and sample["mamba_pages"] > 0 for sample in entries)
                counts = rpc["valkey"][arm]
                if arm == "hash":
                    assert counts["hgetall"]["calls"] >= summary["pages"] * len(entries)
                    assert counts["phprefixes"]["calls"] == 0
                else:
                    assert counts["hgetall"]["calls"] == 0
                    assert counts["eval_ro"]["calls"] == counts["phprefixes"]["calls"] == len(entries)
                record["memory"][arm]["used_memory"] = counts["used_memory"]
                record["memory"][arm]["used_memory_dataset"] = counts["used_memory_dataset"]
            for phase in PHASES:
                completions = [record["metrics"][arm][phase]["completion_sha256"] for arm in ARMS]
                assert summary["output_agreement"][phase] == (completions[0] == completions[1])
            artifacts = {arm: load(root / arm / "dist" / "sources.json") for arm in ARMS}
            assert artifacts["hash"]["commits"] == artifacts["path"]["commits"]
            assert all(sha == artifacts["path"]["sha256"][name]
                       for name, sha in artifacts["hash"]["sha256"].items() if name != "kvcm")
            record["builds"] = artifacts
            rows.append(record)
    for arm in ARMS:
        assert all(record["builds"][arm] == rows[0]["builds"][arm] for record in rows)
    return config, rows


def completion_hash(ids):
    return sha256(json.dumps(ids).encode()).hexdigest()


def prometheus_counter(path, name, label=None):
    return sum(float(line.split()[1]) for line in path.read_text().splitlines()
               if line.startswith((name + "{", name + " ")) and (label is None or label in line))


def mamba_load_counter(path):
    return prometheus_counter(path, "sglang:load_back_tokens_total", 'pool="mamba"')


def summarize(rows):
    by_length = {length: [row for row in rows if row["case"]["length"] == length] for length in LENGTHS}
    return {
        length: {arm: {
            "time": {phase: {metric: median(r["metrics"][arm][phase][metric] for r in same)
                             for metric in METRICS} for phase in PHASES},
            "cold_commands": {cmd: median(r["metrics"][arm]["cold"]["valkey"][cmd]["calls"] for r in same)
                              for cmd in ("hset", "phset", "eval")},
            "cold_traffic_mib": {
                direction: median(r["metrics"][arm]["cold"]["valkey"][f"total_net_{direction}_bytes"]
                                  for r in same) / 2**20
                for direction in ("input", "output")},
            "startup_ms": median(r["metrics"][arm]["startup_ms"] for r in same),
            "restart_ms": median(r["metrics"][arm]["restart_ms"] for r in same),
            "backup_wait_ms": median(r["metrics"][arm]["cold"]["backup_wait_ms"] for r in same),
            "memory": {metric: median(r["memory"][arm].get(metric, 0) for r in same)
                       for metric in ("metadata_keys", "metadata_bytes", "used_memory", "used_memory_dataset",
                                      "binary_alias_values_bytes", "tree_bytes", "alias_bytes")},
            "rpc": {f"p{q}": percentile([sample["ms"] for r in same for sample in r["prefix_rpc"]["samples"][arm]],
                                      q / 100) for q in (50, 95, 99)},
            "mamba_pages": median(sample["mamba_pages"] for r in same for sample in r["prefix_rpc"]["samples"][arm]),
            "rpc_cmd_per_request": {
                cmd: sum(r["prefix_rpc"]["valkey"][arm][cmd]["calls"] for r in same) /
                     sum(len(r["prefix_rpc"]["samples"][arm]) for r in same)
                for cmd in ("hgetall", "eval_ro", "phprefixes", "phgetall", "hget")},
            "rpc_valkey_command_ms": sum(
                r["prefix_rpc"]["valkey"][arm]["hgetall" if arm == "hash" else "eval_ro"]["usec"]
                for r in same) / sum(len(r["prefix_rpc"]["samples"][arm]) for r in same) / 1000,
            "rpc_input_kib": sum(r["prefix_rpc"]["valkey"][arm]["total_net_input_bytes"] for r in same) /
                             sum(len(r["prefix_rpc"]["samples"][arm]) for r in same) / 1024,
            "rpc_output_kib": sum(r["prefix_rpc"]["valkey"][arm]["total_net_output_bytes"] for r in same) /
                              sum(len(r["prefix_rpc"]["samples"][arm]) for r in same) / 1024,
        } for arm in ARMS} for length, same in by_length.items()
    }


def details_tables(config, rows, summarized):
    inference, rpc, resource, startup, commands, writes = [], [], [], [], [], []
    for length, label in LENGTHS.items():
        old, new = (summarized[length][arm] for arm in ARMS)
        for phase, phase_label in PHASES.items():
            vals = [compare(old["time"][phase][item], new["time"][phase][item]) for item in METRICS]
            reused = 0 if phase == "cold" else (length - 1) // 64 * 64
            inference.append((label, phase_label, *vals, f"{reused:,}"))
        rpc.append((label, (length - 1) // 64, config["trials"] * config["rpc_rounds"],
                    *(compare(old["rpc"][f"p{q}"], new["rpc"][f"p{q}"]) for q in (50, 95, 99)),
                    compare(old["rpc_valkey_command_ms"], new["rpc_valkey_command_ms"], 3),
                    compare(old["rpc_input_kib"], new["rpc_input_kib"]),
                    compare(old["rpc_output_kib"], new["rpc_output_kib"])))
        commands.append((label, number(new["mamba_pages"], 0),
                         number(old["rpc_cmd_per_request"]["hgetall"], 0),
                         *(number(new["rpc_cmd_per_request"][cmd], 2)
                           for cmd in ("eval_ro", "phprefixes", "hget", "phgetall"))))
        resource.append((label, *(compare(old["memory"][metric] / unit, new["memory"][metric] / unit, digits)
                                  for metric, unit, digits in (
                                      ("metadata_keys", 1, 0), ("metadata_bytes", 2**20, 3),
                                      ("used_memory", 2**20, 3), ("used_memory_dataset", 2**20, 3))),
                         number(new["memory"]["tree_bytes"] / 2**20, 3),
                         number(new["memory"]["alias_bytes"] / 2**20, 3),
                         number(new["memory"]["binary_alias_values_bytes"] / 2**20, 3)))
        writes.append((label, number(old["cold_commands"]["hset"], 0),
                       number(new["cold_commands"]["hset"], 0),
                       number(new["cold_commands"]["phset"], 0), number(new["cold_commands"]["eval"], 0),
                       compare(old["cold_traffic_mib"]["input"], new["cold_traffic_mib"]["input"], 3),
                       compare(old["cold_traffic_mib"]["output"], new["cold_traffic_mib"]["output"], 3)))
        startup.append((label, number(config["manager_request_timeout_seconds"][str(length)], 0),
                        compare(old["startup_ms"] / 1000, new["startup_ms"] / 1000),
                        compare(old["restart_ms"] / 1000, new["restart_ms"] / 1000),
                        compare(old["backup_wait_ms"], new["backup_wait_ms"])))
    detail = []
    for record in rows:
        size, trial = record["case"]["length"], record["case"]["trial"]
        timestamp = record["case"]["started_utc"]
        for phase, label in PHASES.items():
            a, b = (record["metrics"][arm][phase]["ttft_ms"] for arm in ARMS)
            detail.append((f"{LENGTHS[size]} / {trial}", label, compare(a, b),
                           record["output_agreement"][phase], timestamp))
    return {
        "inference": table(("输入", "阶段", "TTFT（ms）", "端到端（ms）", "TPOT（ms）",
                            "端到端输出（token/s）", "每侧命中 token"), inference, "配对推理中位数"),
        "rpc": table(("输入", "命中页", "每侧样本", "P50（ms）", "P95（ms）", "P99（ms）",
                      "Valkey 执行（ms）", "Valkey 入（KiB）", "Valkey 出（KiB）"), rpc, "完整前缀 RPC"),
        "commands": table(("输入", "Mamba 检查点页", "Hash HGETALL", "Path EVAL_RO", "Path PHPREFIXES",
                           "Path HGET", "Path PHGETALL"), commands, "每次前缀 RPC 的平均命令数"),
        "resource": table(("输入", "块元数据顶层 key", "块元数据（MiB）", "Valkey 分配（MiB）",
                                                                "数据集（MiB）", "Path 树（MiB）", "Path 别名表（MiB）",
                           "Path 别名原始值（MiB）"), resource, "Valkey 内存占用"),
        "writes": table(("输入", "Hash HSET", "Path HSET", "Path PHSET", "Path EVAL",
                         "Valkey 入（MiB）", "Valkey 出（MiB）"),
                        writes, "冷请求到备份确认的 Valkey 命令与流量中位数"),
        "startup": table(("输入", "Connector HTTP 超时（s）", "全栈部署就绪（s）", "重启 SGLang 就绪（s）",
                          "请求返回后等待 L3 备份确认（ms）"), startup, "部署与备份耗时"),
        "detail": table(("档位与轮次", "阶段", "TTFT（ms）", "两侧生成 token 一致", "部署 UTC"),
                        detail, "逐轮观测值"),
    }


def chart(summarized):
    panels = []
    for length, tag in LENGTHS.items():
        stats = summarized[length]
        estimates = [stats[arm]["rpc"]["p50"] for arm in ARMS]
        top = max(estimates)
        bars = "".join(f"<div class='bar-row'><span>{label}</span><div class='track'>"
                       f"<div class='bar {style}' style='width:{value/top*100:.2f}%'></div></div>"
                       f"<strong>{number(value)} ms</strong></div>"
                       for value, label, style in zip(estimates, ("Hash", "Path Hash"), ("hash", "path")))
        panels.append(f"<div class='chart'><h3>{tag} 输入</h3>{bars}</div>")
    return "<div class='charts' aria-label='完整前缀 RPC P50，每档独立刻度'>" + "".join(panels) + "</div>"


def render_prior_attempts(attempts):
    if not attempts:
        return ""
    rows = []
    for attempt in attempts:
        for arm, label in (("hash", "Hash"), ("path", "Path Hash")):
            sample = attempt["arms"][arm]
            rows.append((f'{attempt["trial"]} / {label}', number(sample["ttft_ms"] / 1000, 3),
                         number(attempt["target_cache_tokens"], 0), number(sample["backup_tokens"], 0),
                         number(sample["backup_failed_tokens"], 0), sample["start_write_http_timeouts"]))
    return f"""<details><summary>500k 在默认 1 秒超时下的记录</summary>
<p>两次均使用新部署的配对环境和相同的默认超时。第二次 Path Hash 侧有 3 个
<code>start_write_cache</code> 批次超时，SGLang 记录 16,640 token 写入失败。
正式 500k 数据来自两侧均设为 15 秒的三次新部署。</p>
{table(("配对轮次 / 后端", "冷 TTFT（s）", "待写入 token", "确认写入 token", "写入失败 token", "HTTP 超时批次"),
        rows, "500k 默认超时记录")}</details>"""


def render(run_id, config, rows, prior_attempts=()):
    results = summarize(rows)
    sections = details_tables(config, rows, results)
    a, b = (results[500000][arm] for arm in ARMS)
    builds = rows[0]["builds"]
    version_rows = [(name, sha) for name, sha in builds["hash"]["commits"].items()]
    version_rows.extend((("运行时", "Python 3.11 · PyTorch 2.14.1+cu130 · Transformers 5.19.0"),
                         ("GPU 驱动", "580.126.09"),
                         ("模型 revision", config["model"]["revision"]),
                         ("Hash Manager SHA-256", builds["hash"]["sha256"]["kvcm"]),
                         ("Path Hash Manager SHA-256", builds["path"]["sha256"]["kvcm"])))
    versions = table(("组件", "固定版本"), version_rows, "构建来源")
    agrees = sum(sum(row["output_agreement"].values()) for row in rows)
    evidence_name = "observations.json"
    inference_count = len(rows) * len(ARMS) * len(PHASES)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KVCM Hash 与 Path Hash 的请求长度对比</title>
<style>
:root{{color-scheme:light;--ink:#18272e;--mute:#546870;--line:#dbe5e6;--accent:#006c65;--paper:#fff;--soft:#edf6f4}}
*{{box-sizing:border-box}} body{{margin:0;background:#f3f6f6;color:var(--ink);font:16px/1.7 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}}
main{{max-width:1300px;margin:auto;padding:30px 34px 52px}} header,section{{border:1px solid var(--line);border-radius:15px;background:var(--paper);padding:24px 28px;margin-bottom:16px}}
header{{border-top:5px solid var(--accent)}} h1,h2,h3{{margin:0 0 .55em;line-height:1.25}} h1{{font-size:clamp(28px,4vw,48px);letter-spacing:-.035em}} h2{{font-size:25px}} h3{{font-size:16px}}
p{{margin:.65em 0}} .muted{{color:var(--mute)}} a{{color:#005d56;text-underline-offset:2px}} nav{{display:flex;gap:8px 19px;flex-wrap:wrap;margin-top:16px}}
.callout{{padding:12px 15px;border-radius:5px;border-left:4px solid var(--accent);background:var(--soft)}}
.scroll{{overflow-x:auto;margin:14px 0}} table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--line);white-space:nowrap;text-align:left}} thead th{{background:#ebf3f3}}
tbody tr:hover{{background:#f4f9f8}} .charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}}
.chart{{padding:12px;border:1px solid var(--line);border-radius:9px}} .bar-row{{display:grid;grid-template-columns:5.6em 1fr 6em;gap:6px;align-items:center;font-size:13px}}
.track{{height:9px;border-radius:3px;background:#edf2f2}} .bar{{height:100%;border-radius:3px}} .bar.hash{{background:#557282}} .bar.path{{background:#007367}}
.code-flow{{display:flex;flex-wrap:wrap;align-items:center;gap:8px}} .node{{border:1px solid var(--line);border-radius:8px;padding:9px 12px}} .arrow{{color:var(--accent);font-weight:bold}}
pre,code{{font-family:ui-monospace,Consolas,monospace;font-size:.92em}} pre{{overflow:auto;background:#142730;color:#e8f6f4;padding:13px;border-radius:8px}}
summary{{cursor:pointer;font-weight:650}} li{{margin:.4em 0}}
@media(max-width:600px){{main{{padding:12px 8px}}header,section{{padding:16px 12px}}}}
@media print{{main{{padding:0}}header,section{{border:0;padding:12px 0}}nav{{display:none}}table{{font-size:10px}}th,td{{padding:4px}}}}
</style></head>
<body><main>
<header><h1>Hash 与 Path Hash 的请求长度对比</h1>
<p class="muted">SGLang / HiCache · KVCM Manager · Valkey · 1k / 10k / 100k / 500k 输入 token</p>
<p class="callout">500k 档，完整前缀 RPC 的 P50 为 <strong>{compare(a["rpc"]["p50"], b["rpc"]["p50"])} ms</strong>。
重启后从 L3 读回的首 token 中位数为 <strong>{compare(a["time"]["l3"]["ttft_ms"]/1000, b["time"]["l3"]["ttft_ms"]/1000)} s</strong>。
块位置元数据为 <strong>{compare(a["memory"]["metadata_bytes"]/2**20, b["memory"]["metadata_bytes"]/2**20, 3)} MiB</strong>。</p>
<nav aria-label="目录"><a href="#method">实验过程</a><a href="#inference">推理</a><a href="#rpc">前缀 RPC</a><a href="#memory">Valkey 内存</a><a href="#reproduce">复现</a></nav>
</header>
<section id="method"><h2>实验过程</h2>
<p>四档各 {config["trials"]} 轮，单条请求分别输入 1,000、10,000、100,000、500,000 token。
主机有两张 NVIDIA A10，每张显存 23,028 MiB。CPU 为 Xeon Platinum 8369B，主机有 32 个逻辑 CPU。每轮在 GPU 0 启动原版 Hash，在 GPU 1 启动 Path Hash。每侧新建 Valkey 和 KVCM Manager 容器、空 KV 文件目录以及 SGLang 进程。
同轮两侧使用字节一致的合成 token 序列，固定生成 {config["output_tokens"]} token。</p>
<div class="code-flow" role="group" aria-label="推理和位置查询链路">
<span class="node">SGLang · GPU KV / 主机 KV</span><span class="arrow" aria-hidden="true">→</span>
<span class="node">HiCacheKVCM</span><span class="arrow" aria-hidden="true">→</span>
<span class="node">KVCM Manager</span><span class="arrow" aria-hidden="true">→</span>
<span class="node">Valkey Hash 或 Path Hash</span>
</div>
<p>Connector 按 Manager 返回的位置读写本机 KV 文件。两侧使用 Qwen3.5-0.8B、BF16、TP=1、64-token 页、Triton attention、
{config["prefill_chunk"]:,} token 分块预填充及级别 3 的混合注意力检查点。按系列文档使用静态 YaRN 2×，将上下文扩为 {config["context"]:,}。
每次启动以服务返回的请求长度上限和 GPU 进程归属校验，实际请求长度从响应的 <code>prompt_tokens</code> 核对。
<a href="https://huggingface.co/Qwen/Qwen3.5-0.8B">0.8B 模型卡</a> ·
<a href="https://huggingface.co/Qwen/Qwen3.5-27B-FP8#processing-ultra-long-texts">Qwen3.5 系列 YaRN 配置</a></p>
<ol>
<li>验证新的 Valkey 中只有控制面 key，且 KV 文件目录为空。两侧并行发送一条冷请求，并等待完整页的 L3 备份确认。</li>
<li>重启两侧 SGLang，保留本轮新写入的 KVCM、Valkey 与 KV 文件。交替从每侧顺序发送 L3 读回和紧接着的 GPU 热命中请求，隔轮交换两侧的先后顺序。</li>
<li>停止本轮 SGLang，基于同一个真实 KV 页链，在两侧交替发送 {config["rpc_rounds"]} 次完整前缀 RPC。记录 Valkey 命令计数和内存，再停止这一轮的 Manager 与 Valkey。</li>
</ol>
{sections["startup"]}
{render_prior_attempts(prior_attempts)}
</section>
<section id="inference"><h2>推理端到端</h2>
<p>表中为每档、每阶段的 <strong>Hash → Path Hash</strong> 中位数，括号为 Path Hash 相对变化。L3 读回保留本机文件系统的页缓存。
两套冷请求的 GPU 计算同时运行，L3 读回顺序执行。每次 L3 读回同时校验了 Mamba 检查点的主机到 GPU 传输计数。</p>
{sections["inference"]}
<p>TTFT 从派发请求到收到首个输出 token。端到端到 SSE 结束为止。TPOT 按首尾输出间隔除以 {config["output_tokens"] - 1} 计算。
本轮共 {inference_count} 条推理。在 {agrees}/{len(rows)*len(PHASES)} 个配对请求中，两侧输出 token 序列一致。推理每档每阶段每侧有 {config["trials"]} 个样本。</p>
<details><summary>逐轮 TTFT 与输出一致性</summary>{sections["detail"]}</details>
</section>
<section id="rpc"><h2>完整前缀 RPC</h2>
<p>请求为 <code>GetCacheLocation(QT_PREFIX_MATCH)</code>，覆盖推理写出的全部可复用页。按从客户端派发到读完 HTTP 响应计时，随后检查每页的 KV 位置。
每档每侧合并 {config["trials"] * config["rpc_rounds"]} 个样本，按最近秩计算分位数。下图每个档位使用自己的刻度。</p>
{chart(results)}
{sections["rpc"]}
{sections["commands"]}
<p class="muted">原版 Valkey 执行时间取 <code>HGETALL</code> 累计耗时，Path Hash 取包含子命令的 <code>EVAL_RO</code>。原版按页 pipeline。
Path Hash 版用 <code>PHPREFIXES LENGTHS WITHVALUES</code> 收集路径端点，预期路径缺失时可以通过别名定位。
实测 Path Hash 的 <code>HGETALL</code> 调用数为零。Valkey 流量使用测量窗口内的计数差值，包含该窗口内的控制面流量。</p>
<p>500k 档每次查询的 Mamba 检查点页数中位数为 {number(b["mamba_pages"], 0)}，平均触发
{number(b["rpc_cmd_per_request"]["phgetall"], 2)} 次 <code>PHGETALL</code>。SGLang 先备份 Mamba 状态，再写主 KV。
Connector 在检查点写入中单独提交 block key。Path Hash 的后续 KV 写入优先沿用已经登记的路径，所以这些页由别名精确读取。
<a href="https://github.com/sgl-project/sglang/blob/385262cabbae1ce315ce0576e0219b4e56f29288/python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py#L2057-L2075">备份顺序</a> ·
<a href="https://github.com/yangbodong22011/tair-kvcache/blob/b3e5ab91767e334cdd1906f3f514f05e64629819/kv_cache_manager/py_connector/sglang/connector.py#L1414">检查点 block key</a> ·
<a href="https://github.com/yangbodong22011/tair-kvcache/blob/b3e5ab91767e334cdd1906f3f514f05e64629819/kv_cache_manager/meta/path_hash_redis_client.cc#L46">别名写入</a></p>
</section>
<section id="memory"><h2>Valkey 元数据内存</h2>
{sections["resource"]}
<p>下表记录冷请求开始到 L3 备份确认的 Valkey 命令数和网络流量中位数。Path Hash 的 <code>PHSET</code> 和别名 <code>HSET</code> 包含脚本内部调用。网络流量含测量窗口内的控制面流量。</p>
{sections["writes"]}
<p>块元数据由 <code>MEMORY USAGE SAMPLES 0</code> 统计。原版按块键求和，Path Hash 按路径树和别名 Hash 求和。
路径每段是一个页级 block key 的 8 字节编码，节点字段保存块位置。别名 Hash 将 block key 映射到完整路径。
单条深度为 <em>n</em> 的链在所有别名都按规范路径登记时，原始路径值共 4n(n+1) 字节。
KVCM 实际使用的 KV 与检查点文件由文件后端保存。SGLang 启动自带独立预热，内存统计包含该命名空间内的预热页。
完整前缀 RPC 的页数以实际测试请求可复用页为准。</p>
</section>
<section id="reproduce"><h2>版本与复现</h2>
{versions}
<p>实验 ID <code>{escape(run_id)}</code>。模型 revision 与构建文件 SHA-256 均固定。随机 token 序列由相同的种子及档位、轮次生成。
逐轮记录包含 GPU、温度、显存采样，部署时间、响应时序、Valkey 命令与内存计数以及请求和输出摘要。</p>
<pre><code>./run.sh request-length-repeat --restore
python3 report.py request-length-repeat --out ./published</code></pre>
<p><a href="{evidence_name}">逐轮计数与时序 JSON</a> · <a href="README.md">部署与复现步骤</a> · <a href="environment.json">运行环境</a> · <a href="https://github.com/yangbodong22011/tair-kvcache/commit/b3e5ab91767e334cdd1906f3f514f05e64629819">实测 Path Hash 改动</a></p>
</section>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, rows = audit(ROOT / "results" / args.run_id)
    prior_file = ROOT / "results" / args.run_id / "prior-attempts.json"
    prior_attempts = load(prior_file) if prior_file.is_file() else []
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / OUTPUT_NAME).write_text(render(args.run_id, config, rows, prior_attempts), encoding="utf-8")
    payload = {"run_id": args.run_id, "config": config, "trials": rows, "medians": summarize(rows)}
    if prior_attempts:
        payload["prior_attempts"] = prior_attempts
    (args.out / "observations.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(args.out / OUTPUT_NAME)


if __name__ == "__main__":
    main()
