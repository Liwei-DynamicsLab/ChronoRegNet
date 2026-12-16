"""Verify locally acquired reproduction inputs against registered identities."""
import argparse
import csv
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.tsv"))
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    failed = []
    missing = []
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            path = (root / row["filename"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Manifest path escapes the input directory")
            if not path.is_file():
                missing.append(row["filename"])
                continue
            if path.stat().st_size != int(row["bytes"]):
                failed.append(row["id"])
                continue
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"]:
                failed.append(row["id"])
    if failed or missing:
        issues = []
        if missing:
            issues.append("Missing local files: " + ", ".join(missing))
        if failed:
            issues.append("Input identity failed: " + ", ".join(failed))
        raise SystemExit("\n".join(issues))
    print("INPUT_IDENTITY_PASS")


if __name__ == "__main__":
    main()
