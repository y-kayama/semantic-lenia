from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import PARAMS, DirectTorchSemanticLenia, bootstrap_interval, initial_states
from run_av3o_tangent_lle_confirmation import tangent_directions


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3O2-CLIP-KINK-SENSITIVITY-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3O2_CLIP_KINK_SENSITIVITY_PLAN_20260905_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
O1_SOURCE = Path(__file__).with_name("run_av3o_tangent_lle_confirmation.py")
O1_RESULT = ROOT / "runs" / "SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001" / "result.json"
SEEDS = list(range(326000, 326016))
CONVENTIONS = ["zero", "inclusive_one", "directional"]
STEPS = 4096
BURN_IN = 512
TINY = np.finfo(np.float64).tiny


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def attraction_step_and_tangent(
    model: DirectTorchSemanticLenia, state: torch.Tensor, tangent: torch.Tensor, convention_codes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    potential = model.potential(state)
    dpotential = model.potential(tangent)
    z = (potential - model.params.mu) / model.params.sigma
    exponential = torch.exp(-0.5 * z * z)
    signed = 2.0 * exponential - 1.0
    ds_du = -2.0 * exponential * (potential - model.params.mu) / (model.params.sigma**2)
    ds = ds_du * dpotential
    force = torch.clamp_min(signed, 0.0)
    dforce = torch.where(signed > 0.0, ds, torch.zeros_like(ds))
    preclip = state + model.params.dt * force
    dpreclip = tangent + model.params.dt * dforce
    next_state = torch.clamp(preclip, 0.0, 1.0)

    interior = (preclip > 0.0) & (preclip < 1.0)
    inclusive = (preclip >= 0.0) & (preclip <= 1.0)
    zero_value = torch.where(interior, dpreclip, torch.zeros_like(dpreclip))
    inclusive_value = torch.where(inclusive, dpreclip, torch.zeros_like(dpreclip))
    directional_value = zero_value.clone()
    directional_value = torch.where(preclip == 0.0, torch.clamp_min(dpreclip, 0.0), directional_value)
    directional_value = torch.where(preclip == 1.0, torch.clamp_max(dpreclip, 0.0), directional_value)
    codes = convention_codes.view(-1, 1, 1, 1)
    next_tangent = torch.where(
        codes == 0, zero_value, torch.where(codes == 1, inclusive_value, directional_value)
    )
    kink_count = ((preclip == 0.0) | (preclip == 1.0)).sum(dim=(1, 2, 3)).to(torch.int64)
    return next_state, next_tangent, kink_count


def summarize(values: np.ndarray, seed: int) -> dict:
    return {
        "n": int(values.size),
        "positive_lle_n": int(np.count_nonzero(values > 0.002)),
        "median_lle": float(np.median(values)),
        "median_lle_bootstrap_95ci": bootstrap_interval(values, seed, statistic="median"),
        "minimum_lle": float(np.min(values)),
        "maximum_lle": float(np.max(values)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    device = torch.device("cuda:0")
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    state = initial_states(model, SEEDS)
    attraction_codes = torch.ones(len(SEEDS), dtype=torch.int64, device=device)
    full_codes = torch.zeros(len(SEEDS), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN):
            state = model.step(state, full_codes)
        trajectories = len(SEEDS) * len(CONVENTIONS)
        primary = state[:, None, ...].expand(-1, len(CONVENTIONS), -1, -1, -1).reshape(
            trajectories, PARAMS.channels, PARAMS.size, PARAMS.size
        ).clone()
        direction = tangent_directions(SEEDS, device)
        tangent = direction[:, None, ...].expand(-1, len(CONVENTIONS), -1, -1, -1).reshape_as(primary).clone()
        convention_codes = torch.arange(len(CONVENTIONS), dtype=torch.int64, device=device).repeat(len(SEEDS))
        logs = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        kinks = torch.empty((STEPS, trajectories), dtype=torch.int64, device=device)
        zero_norms = torch.zeros(trajectories, dtype=torch.int64, device=device)
        state_equality_max = 0.0

        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for step_index in range(STEPS):
            next_state, next_tangent, kink_count = attraction_step_and_tangent(
                model, primary, tangent, convention_codes
            )
            grouped = next_state.reshape(len(SEEDS), len(CONVENTIONS), PARAMS.channels, PARAMS.size, PARAMS.size)
            state_equality_max = max(
                state_equality_max,
                float(torch.max(torch.abs(grouped[:, 1:] - grouped[:, :1])).cpu()),
            )
            norm = torch.sqrt(torch.mean(next_tangent * next_tangent, dim=(1, 2, 3)))
            valid = torch.isfinite(norm) & (norm > 0.0)
            step_log = torch.full((trajectories,), float(np.log(TINY)), dtype=torch.float64, device=device)
            step_log[valid] = torch.log(norm[valid])
            logs[step_index] = step_log
            zero_norms += (~valid).to(torch.int64)
            scale = torch.zeros_like(norm)
            scale[valid] = 1.0 / norm[valid]
            tangent = next_tangent * scale[:, None, None, None]
            primary = next_state
            kinks[step_index] = kink_count
        elapsed = time.perf_counter() - started
        peak = int(torch.cuda.max_memory_allocated(device))

    logs_np = logs.cpu().numpy()
    kinks_np = kinks.cpu().numpy()
    zero_np = zero_norms.cpu().numpy()
    records = []
    index = 0
    for seed in SEEDS:
        for convention in CONVENTIONS:
            records.append(
                {
                    "seed": seed,
                    "convention": convention,
                    "tangent_lyapunov_per_step": float(np.mean(logs_np[:, index])),
                    "finite": bool(np.all(np.isfinite(logs_np[:, index]))),
                    "kink_count": int(np.sum(kinks_np[:, index])),
                    "zero_tangent_norm_count": int(zero_np[index]),
                }
            )
            index += 1

    summaries = {
        convention: summarize(
            np.asarray(
                [row["tangent_lyapunov_per_step"] for row in records if row["convention"] == convention],
                dtype=np.float64,
            ),
            335000 + CONVENTIONS.index(convention),
        )
        for convention in CONVENTIONS
    }
    convention_robust = all(
        summary["positive_lle_n"] <= 2 and summary["median_lle_bootstrap_95ci"][1] <= 0.002
        for summary in summaries.values()
    )

    OUTPUT.mkdir(parents=True)
    parts = OUTPUT / "parts"
    parts.mkdir()
    part = parts / "clip_kink_convention_logs.npz"
    np.savez_compressed(
        part,
        tangent_log_growth=logs_np.astype(np.float32),
        kink_count=kinks_np.astype(np.int32),
        seed=np.repeat(np.asarray(SEEDS, dtype=np.int64), len(CONVENTIONS)),
        convention_code=np.tile(np.arange(len(CONVENTIONS), dtype=np.int8), len(SEEDS)),
    )
    source = Path(__file__).resolve()
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(source),
        "model_source_sha256": sha256(MODEL_SOURCE),
        "o1_source_sha256": sha256(O1_SOURCE),
        "o1_result_sha256": sha256(O1_RESULT),
        "seeds": SEEDS,
        "conventions": CONVENTIONS,
        "condition": "attraction_only",
        "dtype": "fp64",
        "steps": STEPS,
        "burn_in": BURN_IN,
        "post_hoc_exploratory": True,
        "does_not_reclassify_o1": True,
        "network": 0,
        "download": 0,
        "package_change": 0,
        "model_forward": 0,
        "paid_cost_jpy": 0,
    }
    write_json(OUTPUT / "run_lock.json", lock)
    technical_gates = {
        "trajectory_count_exact_48": len(records) == 48,
        "all_finite": all(row["finite"] for row in records),
        "state_trajectories_identical_across_conventions": state_equality_max == 0.0,
        "peak_memory_at_most_8_gib": peak <= 8 * 1024**3,
        "network_zero": True,
        "model_forward_zero": True,
        "paid_cost_zero": True,
    }
    result = {
        "run_id": RUN_ID,
        "technical_complete": bool(all(technical_gates.values())),
        "technical_gates": technical_gates,
        "state_equality_max_abs_difference": state_equality_max,
        "trajectory_count": len(records),
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": peak,
        "summaries": summaries,
        "records": records,
        "part_sha256": sha256(part),
        "convention_robust_nonpositive": bool(all(technical_gates.values()) and convention_robust),
        "convention_sensitive": bool(all(technical_gates.values()) and not convention_robust),
        "post_hoc_exploratory": True,
        "does_not_reclassify_o1": True,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {
            "run_id": RUN_ID,
            "status": "complete",
            "convention_robust_nonpositive": result["convention_robust_nonpositive"],
        },
    )
    print(json.dumps({"run_id": RUN_ID, "convention_robust_nonpositive": result["convention_robust_nonpositive"], "elapsed_seconds": elapsed}, indent=2))


if __name__ == "__main__":
    main()
