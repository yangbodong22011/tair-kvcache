#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
candidate="$PWD"
baseline="$(realpath ../sglang-kvcm-baseline)"
mount_source="$baseline/tair-source"
source_commit=b9aedc97128697fc69bc80423e795c82bf088a8f
image=ghcr.io/alibaba/tair-kvcache-kvcm-dev:2026_09_15_04_41_9b2e152
mkdir -p dist logs
test "$(git -C "$mount_source" rev-parse HEAD)" = "$source_commit"
test -z "$(git -C "$mount_source" status --porcelain)"
git -C "$mount_source" apply --check "$candidate/dist/pathhash.patch"
git -C "$mount_source" apply "$candidate/dist/pathhash.patch"
trap 'git -C "$mount_source" apply -R "$candidate/dist/pathhash.patch"' EXIT

docker run --rm --network host \
    -v "$baseline":/lab -v "$candidate":/candidate -w /lab/tair-source --entrypoint bash "$image" -lc '
    set -euo pipefail
    USE_BAZEL_VERSION=6.4.0 bazelisk --nosystem_rc --nohome_rc --output_user_root=/lab/bazel \
        build --config=py311 --jobs=10 --local_ram_resources=32000 --force_pic //kv_cache_manager:main
    install -m755 bazel-bin/kv_cache_manager/main /candidate/dist/kvcm
' > logs/build.log 2>&1

if [ ! -e venv ]; then ln -s "$baseline/venv" venv; fi
if [ ! -e dist/valkey-cli ]; then ln -s "$baseline/dist/valkey-cli" dist/valkey-cli; fi
install -m755 "$baseline/dist/valkey-server-container" dist/valkey-server-container
venv/bin/python - "$baseline" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

path = Path("dist")
manifest = json.loads((Path(sys.argv[1]) / "dist/sources.json").read_text())
for name in ("kvcm", "pathhash.patch"):
    with (path / name).open("rb") as stream:
        manifest["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
manifest.update(kvcm_layout="page_path_hash", kvcm_branch="feature-path-hash-prefix")
(path / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
