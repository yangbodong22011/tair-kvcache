#include "kv_cache_manager/meta/path_hash_redis_client.h"

#include <algorithm>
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
// A standalone checkpoint can acquire its segment path when its full chain arrives.
constexpr char kWriteBlocks[] = R"lua(
local replace = ARGV[1] == '1'
local results = {}
local i = 2
while i <= #ARGV do
    local id = ARGV[i]
    local count = tonumber(ARGV[i + 2])
    local path = redis.call('HGET', KEYS[2], id)
    local target = path or ARGV[i + 1]
    if path and #path == 8 and #ARGV[i + 1] > 8 and count > 0 then
        target = ARGV[i + 1]
        if not replace then
            -- The sidecar and full KV writers can arrive in either order.
            local existing = redis.call('PHGETALL', KEYS[1], path)
            for j = 1, #existing, 2 do
                redis.call('PHSET', KEYS[1], target, 'FIELDS', 1, existing[j], existing[j + 1])
            end
        end
    end
    if count > 0 then
        if replace and path == target then
            redis.call('PHDEL', KEYS[1], path)
        end
        redis.call('PHSET', KEYS[1], target, 'FIELDS', count, unpack(ARGV, i + 3, i + 2 + 2 * count))
        if target ~= path then
            redis.call('HSET', KEYS[2], id, target)
            if path then redis.call('PHDEL', KEYS[1], path) end
        end
    elseif replace and path then
        redis.call('PHDEL', KEYS[1], path)
        redis.call('HDEL', KEYS[2], id)
    end
    results[#results + 1] = 1
    i = i + 3 + 2 * count
end
return results
)lua";

// A block created by a checkpoint, a different chain origin, or an older
// writer may have a different canonical path. Resolve only those point reads.
constexpr char kReadCanonical[] = R"lua(
local result = {}
for i, id in ipairs(ARGV) do
    local path = redis.call('HGET', KEYS[2], id)
    result[i] = path and redis.call('PHGETALL', KEYS[1], path) or {}
end
return result
)lua";

// Readers of exact metadata (write reservation, finish, scans and batch get)
// often request hundreds of pages at once. Resolve one bounded group per
// script and preserve the original RESP reply shape for each operation.
constexpr char kReadExact[] = R"lua(
local op = ARGV[1]
local result = {}
local i = 2
while i <= #ARGV do
    local path = redis.call('HGET', KEYS[2], ARGV[i])
    local n = tonumber(ARGV[i + 1])
    local value
    if path then
        value = redis.pcall(op, KEYS[1], path, unpack(ARGV, i + 2, i + n + 1))
    elseif op == 'PHPATHEXISTS' then
        value = 0
    elseif op == 'PHSCAN' then
        value = {'0', {}}
    else
        value = {}
        if op == 'PHGET' then
            for k = 1, n do value[k] = false end
        end
    end
    result[#result + 1] = value
    i = i + n + 2
end
return result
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
    const bool full_chain = keys == chain;
    std::unordered_map<KeyType, size_t> positions;
    if (!full_chain) {
        positions.reserve(chain.size());
        for (size_t i = 0; i < chain.size(); ++i) {
            positions.try_emplace(chain[i], i);
        }
    }

    // Keep the native WITHVALUES replies in hiredis until all requested
    // positions have been decoded. Masked-out segments need no tree walk.
    constexpr size_t segment_pages = kSegmentBytes / kBlockBytes;
    const size_t segments = (chain.size() + segment_pages - 1) / segment_pages;
    std::vector<bool> wanted(segments, full_chain);
    if (!full_chain) {
        for (const auto key : keys) {
            const auto it = positions.find(key);
            if (it != positions.end()) {
                wanted[it->second / segment_pages] = true;
            }
        }
    }

    std::vector<CmdArgs> commands;
    std::vector<size_t> starts;
    for (size_t segment = 0; segment < segments; ++segment) {
        if (!wanted[segment]) {
            continue;
        }
        const size_t start = segment * segment_pages;
        std::string path;
        path.reserve(kSegmentBytes);
        for (size_t i = start; i < std::min(start + segment_pages, chain.size()); ++i) {
            AppendBlock(path, chain[i]);
        }
        starts.push_back(start);
        commands.push_back({"PHPREFIXES", tree_key_, std::move(path), "LENGTHS", "WITHVALUES"});
    }

    auto replies = commands.empty() ? std::vector<ReplyUPtr>{} : CommandPipeline(commands);
    std::vector<ErrorCode> results(keys.size(), EC_ERROR);
    if (replies.size() != starts.size()) {
        return results;
    }
    std::vector<const redisReply *> by_position(chain.size(), nullptr);
    for (size_t i = 0; i < replies.size(); ++i) {
        const auto *reply = replies[i].get();
        if (!CheckReplyArray(reply)) {
            return results;
        }
        for (size_t k = 0; k < reply->elements; ++k) {
            const auto *row = reply->element[k];
            if (!CheckReplyArray(row) || row->elements != 2 || !CheckReplyInteger(row->element[0])) {
                return results;
            }
            const auto length = row->element[0]->integer;
            if (length <= 0 || static_cast<size_t>(length) > commands[i][2].size() || length % kBlockBytes) {
                return results;
            }
            by_position[starts[i] + length / kBlockBytes - 1] = row->element[1];
        }
    }

    CmdArgs canonical{"EVAL_RO", kReadCanonical, "2", tree_key_, aliases_key_};
    std::vector<size_t> unresolved;
    for (size_t i = 0; i < keys.size(); ++i) {
        size_t pos = i;
        if (!full_chain) {
            const auto it = positions.find(keys[i]);
            pos = it == positions.end() ? chain.size() : it->second;
        }
        if (pos < by_position.size() && by_position[pos]) {
            results[i] = ParseFieldMap(by_position[pos], out[i]);
        } else {
            unresolved.push_back(i);
            canonical.push_back(std::to_string(keys[i]));
        }
    }
    if (!unresolved.empty()) {
        auto exact = CommandPipeline({std::move(canonical)});
        if (exact.size() == 1 && CheckReplyArray(exact[0].get()) && exact[0]->elements == unresolved.size()) {
            for (size_t j = 0; j < unresolved.size(); ++j) {
                const auto i = unresolved[j];
                results[i] = ParseFieldMap(exact[0]->element[j], out[i]);
            }
        }
    }
    return results;
}

std::vector<RedisClient::ReplyUPtr> PathHashRedisClient::TryExecPipeline(const std::vector<CmdArgs> &cmds) {
    if (cmds.empty()) {
        return {};
    }
    const auto is_block = [&](const CmdArgs &cmd) {
        return cmd.size() >= 2 && cmd[1].compare(0, cache_key_prefix_.size(), cache_key_prefix_) == 0;
    };
    if (std::none_of(cmds.begin(), cmds.end(), is_block)) {
        return RedisClient::TryExecPipeline(cmds);
    }

    constexpr size_t max_batch = 128;
    std::vector<CmdArgs> converted;
    std::vector<size_t> batch_sizes;
    for (size_t i = 0; i < cmds.size();) {
        const auto &cmd = cmds[i];
        if (!is_block(cmd)) {
            converted.push_back(cmd);
            batch_sizes.push_back(0);
            ++i;
            continue;
        }
        if (cmd[0] == "DEL" || cmd[0] == "HDEL") {
            CmdArgs translated{"EVAL", kDeleteExact, "2", tree_key_, aliases_key_, cmd[1].substr(cache_key_prefix_.size())};
            translated.insert(translated.end(), cmd.begin() + 2, cmd.end());
            converted.push_back(std::move(translated));
            batch_sizes.push_back(0);
            ++i;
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
            return {};
        }
        CmdArgs batch{"EVAL_RO", kReadExact, "2", tree_key_, aliases_key_, std::move(op)};
        const size_t start = i;
        while (i < cmds.size() && i - start < max_batch && is_block(cmds[i]) && cmds[i][0] == cmd[0]) {
            const auto &item = cmds[i++];
            batch.push_back(item[1].substr(cache_key_prefix_.size()));
            batch.push_back(std::to_string(item.size() - 2));
            batch.insert(batch.end(), item.begin() + 2, item.end());
        }
        converted.push_back(std::move(batch));
        batch_sizes.push_back(i - start);
    }

    auto combined = RedisClient::TryExecPipeline(converted);
    if (combined.size() != converted.size()) {
        return {};
    }
    std::vector<ReplyUPtr> output;
    output.reserve(cmds.size());
    for (size_t i = 0; i < combined.size(); ++i) {
        auto &reply = combined[i];
        if (!batch_sizes[i]) {
            output.push_back(std::move(reply));
            continue;
        }
        if (!CheckReplyArray(reply.get()) || reply->elements != batch_sizes[i]) {
            return {};
        }
        for (size_t k = 0; k < reply->elements; ++k) {
            output.emplace_back(reply->element[k], reply.get_deleter());
            reply->element[k] = nullptr;
        }
    }
    return output;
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
