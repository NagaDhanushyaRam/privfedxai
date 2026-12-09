"""Run the nine specified Flower jobs sequentially, preserving each log."""
import os
import subprocess

from src.eval.experiments import ROOT, checksum, run_path
from src.eval.frozen_models import registry


def main():
    experiment = run_path()
    if experiment is None:
        raise ValueError("Set PRIVFEDXAI_RUN to a new experiment name")
    experiment.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for rep in (1, 2, 3):
        for eps in (10, 5, 1):
            model = f"dp_eps{eps}_r{rep}"
            if (experiment / model).exists():
                raise FileExistsError(experiment / model)
            config = f"experiment='{experiment.name}' dp-epsilon={eps} dp-rep={rep}"
            cmd = ["flwr", "run", ".", "--stream",
                   "--federation-config=num-supernodes=5 client-resources-num-cpus=2",
                   "--run-config", config]
            with (experiment / f"{model}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=ROOT / "fl_app", env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            _, weights, whash, predictions, phash = registry(experiment)[model]
            if checksum(weights) != whash or checksum(predictions) != phash:
                raise ValueError(f"Incomplete or altered output for {model}")
    print("Verified all nine sweep outputs")


if __name__ == "__main__":
    main()
