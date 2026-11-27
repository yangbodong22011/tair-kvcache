# Valkey Page Path Hash 元数据索引

Redis 元数据后端的 `path_hash=1` 选项将每个 instance 的 block 元数据放到同一 hash slot 下的两个 key。Valkey 必须支持 `PHPREFIXES … LENGTHS WITHVALUES`、`PHSET`、`PHGETALL`、`PHGET`、`PHDEL`、`PHSCAN` 和 `PHPATHEXISTS`。SGLang 向 KVCM 传入有序的 page block ID。KV 张量由存储后端承担，本文描述的字段是位置和属性元数据。

- `kvcm:path:{<hex instance_id>}:blocks` 存放 Path Hash。每个 page ID 保留原 int64 位模式，以大端 8 字节编码。连续 8 个 page 为一段，段内每个终点携带该 block 的原生字段。两个实例有不同的 key。
- `kvcm:path:{<hex instance_id>}:aliases` 是普通 Hash。field 是十进制 block ID，value 是该终点的二进制路径。精确位置查询、完成写入、删除、枚举与抽样均可通过 ID 定位。在新数据上，每个 alias 占用的原始 value 长度为 8 至 64 字节。Valkey 对象、字段名、分配器与负载另计。
- 查询需要的各段使用流水线发送 `PHPREFIXES LENGTHS WITHVALUES`。客户端按段起点和返回的字节长度对齐位置，支持 offset mask。KVCM 的位置选择器判断副本状态、可用性与连续性。任一必需的 page 无可用位置时，后面的已存后代不计入命中前缀。
- 单独写入的 checkpoint 可以先落在 8 字节路径。有序 KV 写入到达后，Lua 在同一个原子操作中合并字段、更新 alias、删除原终点。先到达的 sidecar 和后写的 KV 都可通过 block ID 访问。原有长路径和从不同起点写入的链也可以存在。树查询未返回的 block 通过 alias 解析其 canonical path。Valkey 的 `HGET`、`PHGETALL` 与 `EVAL_RO` 计数可观察这条分支。
- 点查保留各自的响应形状。同类型读操作每组最多 128 个 block，按原顺序返回。写入、撤销与清理复用现有 KVCM 契约。GC 的遍历及按 block 抽样使用 alias 的 `HSCAN` 和 `HRANDFIELD`。
- 升级会直接读取已有完整路径的 alias；已经存在的长路径不会因为读取而缩短。容量的 64 字节上限针对采用新布局创建的 alias。部署间对照应使用新建的 instance 和 Valkey。

[实现](../../kv_cache_manager/meta/path_hash_redis_client.cc) · [Redis 元数据适配](../../kv_cache_manager/meta/meta_redis_backend.cc) · [位置选择](../../kv_cache_manager/manager/meta_searcher.cc)

验证记录包括重新部署的 Hash / Path Hash 双环境、输入种子、逐次前缀 RPC、两个 checkpoint 写入顺序和旧完整路径的点查。[实验报告与复现脚本](https://github.com/yangbodong22011/agent-tasks/tree/main/kvcm-path-scenarios)
