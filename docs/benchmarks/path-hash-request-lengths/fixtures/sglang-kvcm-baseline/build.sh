#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
lab="$PWD"
image=ghcr.io/alibaba/tair-kvcache-kvcm-dev:2026_09_15_04_41_9b2e152
tair_ref=${TAIR_REF:-b9aedc97128697fc69bc80423e795c82bf088a8f}
valkey_ref=${VALKEY_REF:-ac4130d401a2bf4a2a876910dd59b4206a7ad000}
sglang_ref=${SGLANG_REF:-385262cabbae1ce315ce0576e0219b4e56f29288}
mkdir -p dist run logs results

build_valkey() {
    docker run --rm --entrypoint bash -v /root/valkey:/src:ro -v "$lab":/lab -w /lab -e GIT_REF="$valkey_ref" "$image" -lc '
        set -euo pipefail
        if [ ! -d /lab/valkey-source/.git ]; then
            git -c safe.directory=/src clone --no-local /src /lab/valkey-source
        fi
        cd /lab/valkey-source
        git -c safe.directory=/src fetch /src "$GIT_REF"
        git checkout --detach FETCH_HEAD
        make -j8 MALLOC=libc OPTIMIZATION=-O2
        install -m755 src/valkey-server /lab/dist/valkey-server-container
        install -m755 src/valkey-cli /lab/dist/valkey-cli
        git rev-parse HEAD > /lab/dist/valkey.commit
    ' > logs/valkey-build.log 2>&1
}

build_kvcm() {
    docker run --rm --network host --entrypoint bash -v /root/tair-kvcache:/src:ro -v "$lab":/lab -w /lab -e GIT_REF="$tair_ref" "$image" -lc '
        set -euo pipefail
        if [ ! -d /lab/tair-source/.git ]; then
            git -c safe.directory=/src clone --no-local /src /lab/tair-source
        fi
        cd /lab/tair-source
        git -c safe.directory=/src fetch /src "$GIT_REF"
        git checkout --detach FETCH_HEAD
        USE_BAZEL_VERSION=6.4.0 bazelisk --nosystem_rc --nohome_rc --output_user_root=/lab/bazel build \
            --config=py311 --jobs=8 --local_ram_resources=24000 --force_pic \
            //kv_cache_manager:main \
            //kv_cache_manager/client/pybind:kvcm_py_client_lib_wheel \
            //kv_cache_manager/py_connector/sglang:kvcm_sglang_connector_wheel
        install -m755 bazel-bin/kv_cache_manager/main /lab/dist/kvcm
        sha=$(git rev-parse --short=8 HEAD)
        for target in kvcm_py_client kvcm_sglang_connector; do
            case "$target" in
                kvcm_py_client) dir=client/pybind ;;
                kvcm_sglang_connector) dir=py_connector/sglang ;;
            esac
            file=$(find -L "bazel-bin/kv_cache_manager/$dir" -maxdepth 1 -name "${target}-*.whl" -print -quit)
            test -f "$file"
            cp "$file" "/lab/dist/${target}-0.0.1+g${sha}-cp311-cp311-manylinux_2_32_x86_64.whl"
        done
        git rev-parse HEAD > /lab/dist/tair-kvcache.commit
    ' > logs/kvcm-build.log 2>&1
}

build_sglang() {
    local source=/root/sglang
    if [ "$(git -C "$source" rev-parse HEAD)" != "$sglang_ref" ] || [ -n "$(git -C "$source" status --porcelain)" ]; then
        printf 'Set SGLANG_REF to the full commit checked out in a clean /root/sglang.\n' >&2
        return 1
    fi
    python3 -m venv --system-site-packages venv
    venv/bin/python -m pip install setuptools-scm setuptools-rust wheel
    SGLANG_BUILD_RUST_EXTS=none venv/bin/python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist "$source/python"
    printf '%s\n' "$sglang_ref" > dist/sglang.commit
}

install_wheels() {
    local sglang_sha tair_sha
    sglang_sha=$(cut -c1-9 dist/sglang.commit)
    tair_sha=$(cut -c1-8 dist/tair-kvcache.commit)
    venv/bin/python -m pip install --no-deps --force-reinstall \
        dist/sglang-*+g"${sglang_sha}"-*.whl \
        dist/kvcm_py_client-*+g"${tair_sha}"-*.whl \
        dist/kvcm_sglang_connector-*+g"${tair_sha}"-*.whl
    venv/bin/python -m pip install --no-deps -r runtime-overrides.txt
    venv/bin/python - "$image" <<'PYTHON'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

dist = Path("dist")
names = ("sglang", "tair-kvcache", "valkey")
commits = {name: (dist / f"{name}.commit").read_text().strip() for name in names}
image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", sys.argv[1]], text=True).strip()
sgl = list(dist.glob(f"sglang-*+g{commits['sglang'][:9]}-*.whl"))
kvcm = list(dist.glob(f"kvcm_*+g{commits['tair-kvcache'][:8]}-*.whl"))
files = [dist / name for name in ("kvcm", "valkey-server-container", "valkey-cli")] + sgl + kvcm
artifacts = {}
for path in files:
    with path.open("rb") as stream:
        artifacts[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
info = dict(commits=commits, image=sys.argv[1], image_id=image, sha256=artifacts)
(dist / "sources.json").write_text(json.dumps(info, indent=2) + "\n")
PYTHON
}

case "${1:-all}" in
    all) build_valkey; build_kvcm; build_sglang > logs/sglang-build.log 2>&1; install_wheels ;;
    valkey) build_valkey ;;
    kvcm) build_kvcm ;;
    sglang) build_sglang > logs/sglang-build.log 2>&1 ;;
    install) install_wheels ;;
    *) printf 'Usage: %s [all|valkey|kvcm|sglang|install]\n' "$0" >&2; exit 2 ;;
esac
