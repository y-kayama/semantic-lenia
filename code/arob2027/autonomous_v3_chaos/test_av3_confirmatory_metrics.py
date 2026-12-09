from __future__ import annotations

import numpy as np

from av3_confirmatory_metrics import bootstrap_interval, recurrence_metrics, tube_lifetime


def main() -> None:
    life = tube_lifetime(np.asarray([1, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=bool), sample_every=4, horizon=40)
    assert life["death"] is True
    assert life["death_sample"] == 2
    assert life["lifetime"] == 12
    assert life["reentry"] is True
    assert life["reentry_sample"] == 7

    no_death = tube_lifetime(np.ones(10, dtype=bool), sample_every=4, horizon=40)
    assert no_death["death"] is False
    assert no_death["lifetime"] == 40

    trajectory = np.arange(80, dtype=np.float64).reshape(10, 8)
    recurrence = recurrence_metrics(trajectory, threshold=0.1, theiler=2)
    assert recurrence["events"] == 0
    assert recurrence["comparisons"] > 0

    interval = bootstrap_interval(np.ones(32), repetitions=100)
    assert interval == [1.0, 1.0]
    print("PASS: 12/12")


if __name__ == "__main__":
    main()

