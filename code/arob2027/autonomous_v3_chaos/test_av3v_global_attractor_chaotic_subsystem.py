from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "SL8B-AV3V-GLOBAL-ATTRACTOR-CHAOTIC-SUBSYSTEM-20260906-001"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    result = json.loads((RUN / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    assert all(result["certificate_gates"].values())
    assert all(value is True for key, value in result["theorem"].items() if isinstance(value, bool))
    assert result["theorem"]["topological_entropy_lower_bound_nats_per_step"] > 0.69

    source_paths = {
        "v3r": ROOT / "runs" / "SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001" / "result.json",
        "v3s": ROOT / "runs" / "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001" / "result.json",
        "v3t": ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json",
        "v3u": ROOT / "runs" / "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001" / "result.json",
    }
    for name, path in source_paths.items():
        assert sha256(path) == result["inputs"]["input_sha256"][name]

    assert result["finite_horizon_support_not_used_as_theorem_gate"]["v3u_classification"] == "finite-horizon attractor evidence supported"
    assert "entire global attractor is transitive" in result["claim_boundary"]["not_proved"][0]
    print("v3-V global-attractor theorem certificate tests: PASS")


if __name__ == "__main__":
    main()
