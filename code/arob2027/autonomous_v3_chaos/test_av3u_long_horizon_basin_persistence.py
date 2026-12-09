from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    result = json.loads((RUN / "result.json").read_text(encoding="utf-8"))
    raw_path = ROOT / result["raw"]["path"]
    assert sha256(raw_path) == result["raw"]["sha256"]
    assert result["classification"] == "finite-horizon attractor evidence supported"
    assert all(result["technical_gates"].values())
    assert all(result["attractor_evidence_gates"].values())
    assert not any(result["saddle_evidence_gates"].values())

    with np.load(raw_path) as raw:
        metrics = np.asarray(raw["metrics"])
        logs = np.asarray(raw["tangent_log_growth"], dtype=np.float64)
        features = np.asarray(raw["features"])
        checkpoints = np.asarray(raw["checkpoint_states"])
        final_state = np.asarray(raw["final_state"])
        assert metrics.shape == (32768, 48, 3)
        assert logs.shape == (32768, 16)
        assert features.shape == (512, 48, 192)
        assert checkpoints.shape == (5, 48, 3, 32, 32)
        assert final_state.shape == (48, 3, 32, 32)
        assert np.array_equal(checkpoints[-1], final_state)
        assert np.isfinite(metrics).all() and np.isfinite(logs).all() and np.isfinite(features).all()
        assert np.min(checkpoints) >= 0.0 and np.max(checkpoints) <= 1.0
        assert not np.any(metrics[:, :, 0] < 1e-12)

        for checkpoint in (4096, 8192, 16384, 24576, 32768):
            recalculated = np.mean(logs[:checkpoint], axis=0)
            saved = np.asarray(result["leading_tangent"]["checkpoints"][str(checkpoint)]["values"])
            assert np.max(np.abs(recalculated - saved)) < 1e-15
            assert np.all(recalculated > 0.0)

        for metric_index, name in enumerate(("mass", "spatial_variance", "boundary_fraction")):
            first = float(np.median(metrics[16384:24576, :, metric_index]))
            second = float(np.median(metrics[24576:32768, :, metric_index]))
            saved = result["stationarity"][name]
            assert first == saved["window_a_median"]
            assert second == saved["window_b_median"]
            assert saved["relative_change"] <= 0.10

    print("v3-U long-horizon basin persistence tests: PASS")


if __name__ == "__main__":
    main()
