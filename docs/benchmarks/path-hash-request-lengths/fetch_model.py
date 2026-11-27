#!/usr/bin/env python3
"""Fetch the fixed model revision used in the request-length experiment."""
import json
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

snapshot = snapshot_download(REPO, revision=REVISION, max_workers=4,
                             allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"])
output = Path(__file__).resolve().parent / "model.json"
output.write_text(json.dumps({"repo": REPO, "revision": REVISION, "snapshot": snapshot}, indent=2) + "\n")
print(output)
