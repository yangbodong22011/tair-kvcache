# KVCM Path Hash 请求长度实验

打开 [HTML 报告](kvcm-pathhash-request-lengths.html) 查看四档对比和实验过程。[observations.json](observations.json) 保存逐轮结果、请求摘要、启动校验、HTTP 时序和 Valkey 原始计数差值。

## 在已有部署的主机复跑

执行实验需要同一台有两张 NVIDIA A10 的主机。GPU 0 测原版 Hash，GPU 1 测 Path Hash。脚本复用两套实验构建目录，按轮次创建新的 Valkey、Manager、SGLang 和 KV 文件目录。固定采样参数、模型 revision 和随机种子见运行脚本及报告。

默认读取以下目录。用 `KVCM_LAB_PARENT` 可以修改上级目录。将构建目录和实验目录放在同一文件系统，可通过硬链接复用二进制。

- `/root/agent-tasks/sglang-kvcm-baseline`
- `/root/agent-tasks/sglang-kvcm-pathhash`

在当前目录执行，使用新的实验 ID。

```bash
kvcm_lab_parent=${KVCM_LAB_PARENT:-/root/agent-tasks}
kvcm_python="$kvcm_lab_parent/sglang-kvcm-baseline/venv/bin/python"
HF_HUB_DISABLE_XET=1 "$kvcm_python" fetch_model.py
./run.sh repeat-01 --restore
python3 report.py repeat-01 --out ./published
cp README.md ./published/README.md
cp environment.json ./published/environment.json
```

`run.sh` 停止两套日常实验 SGLang 以释放 GPU。测量在独立目录及端口上运行。日常两套 Manager、Valkey 和 7B 模型已部署时，可用 `--restore` 在测量结束后恢复日常推理。日志在 `logs/`，各轮原始输出在 `results/<run-id>/`，包括启动命令、完整 Prometheus 快照和 SSE 响应。重跑同一个实验 ID 可以继续使用已完成的样本。要重试中途失败的轮次，先归档该轮目录，保留原始记录。

500k 的正式测量将两侧 Connector 到 Manager 的 HTTP 超时统一设为 15 秒，其他档位使用 1 秒。默认超时下的两次 500k 记录独立保留，证据包中位于 `attempts/sizes-v1-default-timeout/`。

## 重建两套 KVCM 构建目录

`fixtures/` 保存实验目录的脚本和配置。准备 Docker、CUDA 和与实测清单一致的 Python 运行时。在 `/root/sglang`、`/root/tair-kvcache`、`/root/valkey` 准备固定提交的 checkout。SGLang 构建需干净工作树。使用新上级目录构建可以保留现有实验二进制。 [SGLang](https://github.com/sgl-project/sglang/commit/385262cabbae1ce315ce0576e0219b4e56f29288) · [KVCM 原版](https://github.com/alibaba/tair-kvcache/commit/b9aedc97128697fc69bc80423e795c82bf088a8f) · [Valkey](https://github.com/valkey-io/valkey/commit/ac4130d401a2bf4a2a876910dd59b4206a7ad000)

```bash
export KVCM_LAB_PARENT=/root/agent-tasks-rebuild
mkdir -p "$KVCM_LAB_PARENT"
cp -a fixtures/sglang-kvcm-baseline "$KVCM_LAB_PARENT/"
cp -a fixtures/sglang-kvcm-pathhash "$KVCM_LAB_PARENT/"
"$KVCM_LAB_PARENT/sglang-kvcm-baseline/build.sh" all
"$KVCM_LAB_PARENT/sglang-kvcm-pathhash/build.sh"
```

在新实验目录运行时可以省略 `--restore`。所需 GPU 驱动、Python 和软件包版本见 [environment.json](environment.json)。

任务测的是单条请求的 1,000、10,000、100,000、500,000 个输入 token。每档均重复部署三轮，每条请求输出 16 个 token。输出序列在指标档案中以 SHA-256 记录。模型访问和构建工件由公开地址及本地源 checkout 提供。
