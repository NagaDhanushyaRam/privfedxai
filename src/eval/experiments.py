"""Named training outputs. Each completed model has its own immutable receipt."""
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"


def run_path(name=None):
    name = name or os.environ.get("PRIVFEDXAI_RUN")
    if not name:
        return None
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Choose a run name containing letters, digits, underscores or hyphens")
    return RUNS / name


def start_model(name, experiment=None):
    path = run_path(experiment)
    if path is None:
        raise ValueError("Set PRIVFEDXAI_RUN or the Flower experiment configuration before training")
    directory = path / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def checksum(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finish_model(directory, auc):
    receipt = {"model": directory.name, "validation_auc": float(auc),
               "weights_sha256": checksum(directory / "weights.pt"),
               "validation_sha256": checksum(directory / "validation.npz")}
    staged = directory / "manifest.tmp"
    staged.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    staged.rename(directory / "manifest.json")
