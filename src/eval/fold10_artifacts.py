"""Publication and verification of one complete fold-10 prediction set."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.eval.experiments import checksum

MODELS = ("cnn", "attn", "fl", *(f"dp_eps{e}_r{r}" for e in (10, 5, 1) for r in (1, 2, 3)))
MANIFEST = "FOLD10_PROBS.sha256.txt"


def verify(directory):
    expected = {f"{model}_test_probs.npz" for model in MODELS}
    lines = (directory / MANIFEST).read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        digest, name = line.split()
        if name not in expected or checksum(directory / name) != digest.lower():
            raise ValueError(f"Unexpected or altered prediction file: {name}")
        expected.remove(name)
    if expected:
        raise ValueError(f"Missing manifest entries: {sorted(expected)}")


def publish(directory, ids, probs):
    if directory.exists():
        raise FileExistsError(directory)
    if set(probs) != set(MODELS):
        raise ValueError("Expected predictions for all twelve study models")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staged = Path(temp) / "predictions"
        staged.mkdir()
        lines = []
        for model in MODELS:
            path = staged / f"{model}_test_probs.npz"
            np.savez(path, ecg_id_test=ids, P_test=probs[model])
            lines.append(f"{checksum(path)}  {path.name}")
        (staged / MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")
        verify(staged)
        staged.rename(directory)
