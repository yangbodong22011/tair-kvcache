#!/usr/bin/env python3
"""Package measured data and executable reproduction files without model weights or KV tensors."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_NAME = "kvcm-pathhash-request-lengths-evidence.zip"


def trial_files(trial):
    yield from (file for file in trial.iterdir() if file.is_file())
    for arm in ("hash", "path"):
        folder = trial / arm
        for pattern in ("run/*.json", "dist/sources.json", "logs/*.log"):
            yield from folder.glob(pattern)


def files_for_run(run_id):
    pub = ROOT / "published"
    for file in pub.rglob("*"):
        relative = file.relative_to(pub)
        if file.is_file() and "__pycache__" not in relative.parts:
            yield relative.as_posix(), file
    trials = ROOT / "results" / run_id
    config = json.loads((trials / "configuration.json").read_text())
    assert len(list(trials.glob("*/summary.json"))) == len(config["lengths"]) * config["trials"]
    archive = ROOT / "attempts" / f"{run_id}-default-timeout"
    for folder in (trials, archive):
        if folder.is_dir():
            for path in folder.iterdir():
                for file in trial_files(path) if path.is_dir() else (path,):
                    yield file.relative_to(ROOT).as_posix(), file
    for file in (ROOT / "logs").glob(f"{run_id}*"):
        if file.is_file():
            yield file.relative_to(ROOT).as_posix(), file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive = args.out / ARCHIVE_NAME
    temp = archive.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as dest:
        hashes = []
        for name, file in sorted(files_for_run(args.run_id)):
            with file.open("rb") as data:
                hashes.append(f"{file_digest(data, 'sha256').hexdigest()}  {name}\n")
            dest.write(file, name)
        dest.writestr("CHECKSUMS.sha256", "".join(hashes))
    with ZipFile(temp) as done:
        assert done.testzip() is None
    temp.replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
