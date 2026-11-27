#pragma once

#include "kv_cache_manager/common/redis_client.h"
#include "kv_cache_manager/meta/types.h"

namespace kv_cache_manager {

class PathHashRedisClient final : public RedisClient {
public:
    PathHashRedisClient(const StandardUri &uri, const std::string &instance_id, std::string cache_key_prefix);

    std::vector<ErrorCode> WriteBlocks(const KeyVector &keys,
                                       const FieldMapVec &fields,
                                       const KeyVector *chain,
                                       bool replace);
    std::vector<ErrorCode> GetPrefixFields(const KeyVector &keys, const KeyVector &chain, FieldMapVec &out);
    ErrorCode ScanBlocks(const std::string &cursor, int64_t limit, std::string &next, std::vector<std::string> &keys);
    ErrorCode SampleBlocks(int64_t count, std::vector<std::string> &keys);

protected:
    std::vector<ReplyUPtr> TryExecPipeline(const std::vector<CmdArgs> &cmds) override;

private:
    std::string cache_key_prefix_;
    std::string tree_key_;
    std::string aliases_key_;
};

} // namespace kv_cache_manager
