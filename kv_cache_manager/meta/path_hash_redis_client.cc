#include "kv_cache_manager/meta/path_hash_redis_client.h"

#include <unordered_map>

namespace kv_cache_manager {
namespace {

constexpr size_t kBlockBytes = sizeof(uint64_t);
constexpr size_t kSegmentBytes = 8 * kBlockBytes;

void AppendBlock(std::string &path, KeyType block) {
    const auto bits = static_cast<uint64_t>(block);
    for (size_t byte = kBlockBytes; byte > 0; --byte) {
        path.push_back(static_cast<char>((bits >> ((byte - 1) * 8)) & 0xff));
    }
}

struct BlockPath {
    std::string bytes;
    std::unordered_map<KeyType, size_t> depths;

    explicit BlockPath(const KeyVector *chain) {
        if (!chain) {
            return;
        }
        bytes.reserve(chain->size() * kBlockBytes);
        depths.reserve(chain->size());
        for (const auto block : *chain) {
            AppendBlock(bytes, block);
            depths.try_emplace(block, bytes.size());
        }
    }
};

// Keep a single location payload per block. The alias is needed because
// finish, revoke, and exact reads identify a block without its ancestors.
// Keep the canonical path stable until its last field is removed.
constexpr char kWriteBlocks[] = R"lua(
local replace = ARGV[1] == '1'
local results = {}
local i = 2
while i <= #ARGV do
    local id = ARGV[i]
    local count = tonumber(ARGV[i + 2])
    local path = redis.call('HGET', KEYS[2], id)
    if replace and path then
        redis.call('PHDEL', KEYS[1], path)
    end
    if count > 0 then
        local target = path or ARGV[i + 1]
        redis.call('PHSET', KEYS[1], target, 'FIELDS', count, unpack(ARGV, i + 3, i + 2 + 2 * count))
        if not path then
            redis.call('HSET', KEYS[2], id, target)
        end
    elseif replace and path then
        redis.call('HDEL', KEYS[2], id)
    end
    results[#results + 1] = 1
    i = i + 3 + 2 * count
end
return results
)lua";

// The result is aligned to the requested block keys, preserving masked
// positions and explicit misses for the existing KVCM location selector.
constexpr char kReadPrefix[] = R"lua(
local chain = ARGV[1]
local width = tonumber(ARGV[2])
local fields_by_depth = {}
for offset = 0, #chain - 1, width do
    local segment = string.sub(chain, offset + 1, offset + width)
    local rows = redis.call('PHPREFIXES', KEYS[1], segment, 'LENGTHS', 'WITHVALUES')
    for _, row in ipairs(rows) do
        fields_by_depth[offset + row[1]] = row[2]
    end
end
local result = {}
for i = 3, #ARGV, 2 do
    local fields = fields_by_depth[tonumber(ARGV[i])]
    if not fields then
        local path = redis.call('HGET', KEYS[2], ARGV[i + 1])
        if path then
            fields = redis.call('PHGETALL', KEYS[1], path)
        end
    end
    result[#result + 1] = fields or {}
end
return result
)lua";

constexpr char kReadExact[] = R"lua(
local path = redis.call('HGET', KEYS[2], ARGV[1])
if ARGV[2] == 'PHPATHEXISTS' then
    return path and redis.call('PHPATHEXISTS', KEYS[1], path) or 0
end
return redis.call(ARGV[2], KEYS[1], path or '', unpack(ARGV, 3))
)lua";

constexpr char kDeleteExact[] = R"lua(
local path = redis.call('HGET', KEYS[2], ARGV[1])
if not path then
    return 0
end
local removed = redis.call('PHDEL', KEYS[1], path, unpack(ARGV, 2))
if redis.call('PHPATHEXISTS', KEYS[1], path) == 0 then
    redis.call('HDEL', KEYS[2], ARGV[1])
end
return removed
)lua";

} // namespace

PathHashRedisClient::PathHashRedisClient(const StandardUri &uri,
                                         const std::string &instance_id,
                                         std::string cache_key_prefix)
    : RedisClient(uri), cache_key_prefix_(std::move(cache_key_prefix)) {
    constexpr char digits[] = "0123456789abcdef";
    std::string key = "kvcm:path:{";
    for (const unsigned char byte : instance_id) {
        key.push_back(digits[byte >> 4]);
        key.push_back(digits[byte & 0xf]);
    }
    key.push_back('}');
    tree_key_ = key + ":blocks";
    aliases_key_ = key + ":aliases";
}

std::vector<ErrorCode> PathHashRedisClient::WriteBlocks(const KeyVector &keys,
                                                        const FieldMapVec &fields,
                                                        const KeyVector *chain,
                                                        bool replace) {
    if (keys.empty() || keys.size() != fields.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }
    BlockPath path(chain);
    CmdArgs command{"EVAL", kWriteBlocks, "2", tree_key_, aliases_key_, replace ? "1" : "0"};
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto depth = path.depths.find(keys[i]);
        std::string target;
        if (depth == path.depths.end()) {
            AppendBlock(target, keys[i]);
        } else {
            const size_t start = (depth->second - 1) / kSegmentBytes * kSegmentBytes;
            target = path.bytes.substr(start, depth->second - start);
        }
        command.push_back(std::to_string(keys[i]));
        command.push_back(std::move(target));
        command.push_back(std::to_string(fields[i].size()));
        for (const auto &[name, value] : fields[i]) {
            command.push_back(name);
            command.push_back(value);
        }
    }
    auto replies = CommandPipeline({std::move(command)});
    if (replies.size() != 1 || !CheckReplyArray(replies[0].get()) || replies[0]->elements != keys.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> results;
    results.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results.push_back(CheckReplyInteger(replies[0]->element[i]) ? EC_OK : EC_ERROR);
    }
    return results;
}

std::vector<ErrorCode>
PathHashRedisClient::GetPrefixFields(const KeyVector &keys, const KeyVector &chain, FieldMapVec &out) {
    out.assign(keys.size(), FieldMap{});
    if (keys.empty()) {
        return {};
    }
    BlockPath path(&chain);
    CmdArgs command{"EVAL_RO", kReadPrefix, "2", tree_key_, aliases_key_, std::move(path.bytes),
                    std::to_string(kSegmentBytes)};
    for (auto key : keys) {
        const auto depth = path.depths.find(key);
        command.push_back(std::to_string(depth == path.depths.end() ? 0 : depth->second));
        command.push_back(std::to_string(key));
    }
    auto replies = CommandPipeline({std::move(command)});
    if (replies.size() != 1 || !CheckReplyArray(replies[0].get()) || replies[0]->elements != keys.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> results;
    results.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results.push_back(ParseFieldMap(replies[0]->element[i], out[i]));
    }
    return results;
}

std::vector<RedisClient::ReplyUPtr> PathHashRedisClient::TryExecPipeline(const std::vector<CmdArgs> &cmds) {
    std::vector<CmdArgs> converted;
    converted.reserve(cmds.size());
    for (const auto &cmd : cmds) {
        if (cmd.size() < 2 || cmd[1].compare(0, cache_key_prefix_.size(), cache_key_prefix_) != 0) {
            converted.push_back(cmd);
            continue;
        }
        const auto id = cmd[1].substr(cache_key_prefix_.size());
        if (cmd[0] == "DEL" || cmd[0] == "HDEL") {
            CmdArgs translated{"EVAL", kDeleteExact, "2", tree_key_, aliases_key_, id};
            translated.insert(translated.end(), cmd.begin() + 2, cmd.end());
            converted.push_back(std::move(translated));
            continue;
        }

        std::string op;
        if (cmd[0] == "HGETALL") {
            op = "PHGETALL";
        } else if (cmd[0] == "HMGET") {
            op = "PHGET";
        } else if (cmd[0] == "EXISTS") {
            op = "PHPATHEXISTS";
        } else if (cmd[0] == "HSCAN") {
            op = "PHSCAN";
        } else {
            // Current metadata mutations use WriteBlocks or the delete script.
            return {};
        }

        CmdArgs translated{"EVAL_RO", kReadExact, "2", tree_key_, aliases_key_, id, std::move(op)};
        translated.insert(translated.end(), cmd.begin() + 2, cmd.end());
        converted.push_back(std::move(translated));
    }
    return RedisClient::TryExecPipeline(converted);
}

ErrorCode PathHashRedisClient::ScanBlocks(const std::string &cursor,
                                           int64_t limit,
                                           std::string &next,
                                           std::vector<std::string> &keys) {
    auto replies = CommandPipeline({{"HSCAN", aliases_key_, cursor, "COUNT", std::to_string(limit), "NOVALUES"}});
    keys.clear();
    next.clear();
    if (replies.size() != 1 || !CheckReplyArray(replies[0].get()) || replies[0]->elements != 2 ||
        !GetReplyStrOrNil(replies[0]->element[0], next) || !CheckReplyArray(replies[0]->element[1])) {
        return EC_ERROR;
    }
    const auto *ids = replies[0]->element[1];
    for (size_t i = 0; i < ids->elements; ++i) {
        std::string id;
        if (!GetReplyStrOrNil(ids->element[i], id)) {
            keys.clear();
            next.clear();
            return EC_ERROR;
        }
        keys.push_back(cache_key_prefix_ + id);
    }
    return EC_OK;
}

ErrorCode PathHashRedisClient::SampleBlocks(int64_t count, std::vector<std::string> &keys) {
    keys.clear();
    if (count <= 0) {
        return EC_OK;
    }
    auto replies = CommandPipeline({{"HRANDFIELD", aliases_key_, std::to_string(count)}});
    if (replies.size() != 1 || !CheckReplyArray(replies[0].get())) {
        return EC_ERROR;
    }
    for (size_t i = 0; i < replies[0]->elements; ++i) {
        std::string id;
        if (!GetReplyStrOrNil(replies[0]->element[i], id)) {
            keys.clear();
            return EC_ERROR;
        }
        keys.push_back(cache_key_prefix_ + id);
    }
    return EC_OK;
}

} // namespace kv_cache_manager
