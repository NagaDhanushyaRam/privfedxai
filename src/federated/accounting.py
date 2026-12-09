"""Schedule checks and local step receipts for the five-client simulation."""
import json
from pathlib import Path

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


def validate_schedule(rounds, horizon):
    if not 1 <= rounds <= horizon:
        raise ValueError(f"Requested {rounds} rounds with calibration horizon {horizon}")


def multiplier(batches, epochs, epsilon, delta):
    return get_noise_multiplier(target_epsilon=epsilon, target_delta=delta,
                                sample_rate=1 / batches, epochs=epochs)


def component_epsilon(directory, client, rounds, delta):
    accountant = RDPAccountant()
    for index in range(1, rounds + 1):
        path = Path(directory) / client / f"{index}.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        accountant.history.append((receipt["sigma"], receipt["sample_rate"], receipt["steps"]))
    return accountant.get_epsilon(delta)
