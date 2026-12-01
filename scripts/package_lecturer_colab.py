"""Package only reviewed public-law examples and the two portable training modules."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.raft_training_contract import load_reviewed_splits

CURRENT_DATA = ROOT / "data/training/lecturer_submission_20261115_v15"
CURRENT_NAMESPACE = "lecturer_colab_labels_v15"


def package(output: Path, data_dir: Path | None = None, namespace: str = CURRENT_NAMESPACE) -> dict:
    if not namespace.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Package namespace must be a single folder name")
    if output.exists():
        raise FileExistsError("Preserve existing experiment packages; use a new output path")
    data_dir = data_dir or CURRENT_DATA
    load_reviewed_splits(data_dir, for_training=True)
    files = {
        f"{namespace}/raft_training_contract.py": ROOT / "scripts/raft_training_contract.py",
        f"{namespace}/run_lecturer_sft.py": ROOT / "scripts/run_lecturer_sft.py",
    }
    for name in ("manifest.json", "semantic_review.json", "vietlabor_raft_train.jsonl", "vietlabor_raft_val.jsonl"):
        files[f"{namespace}/data/{name}"] = data_dir / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for target, source in files.items():
            # A source mtime must not change the checksum of identical reviewed code/data.
            entry = zipfile.ZipInfo(target, date_time=(2026, 11, 13, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, source.read_bytes())
    return {"file": str(output), "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "members": list(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New ZIP path; existing files are never overwritten")
    parser.add_argument("--data-dir", type=Path, default=CURRENT_DATA)
    parser.add_argument("--namespace", default=CURRENT_NAMESPACE)
    args = parser.parse_args()
    result = package(args.output, args.data_dir, args.namespace)
    print(json.dumps(result, indent=2))
