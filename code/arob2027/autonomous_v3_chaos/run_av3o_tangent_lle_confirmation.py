from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import (
    PARAMS,
    DirectTorchSemanticLenia,
    block_features_batch,
    bootstrap_interval,
    initial_states,
    load_calibration,
    near_periodic,
    recurrence_metrics,
    spectral_entropy,
)


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3O_TANGENT_LLE_CONFIRMATION_PREREG_20260905_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
CALIBRATION = ROOT / "runs" / "SL8B-AV3B-PCA-EKG-CALIBRATION-20260827-001" / "pca_ekg_calibration.npz"
PARAMETER_SOURCE = ROOT / "runs" / "SL8B-AV3A-FEASIBILITY-EXPLORE096-20260827-001" / "result.json"
N3_RESULT = ROOT / "runs" / "SL8B-AV3N3-CLIP-AWARE-PRECISION-CONFIRM-20260905-001" / "result.json"
SEEDS = list(range(326000, 326016))
ORACLE_SEEDS = [326900, 326901, 326902, 326903]
CONDITIONS = ["full", "attraction_only", "norm_matched_sham"]
STEPS = 4096
BURN_IN = 512
SAMPLE_EVERY = 8
CHECKPOINTS = [1024, 2048, 4096]
TINY = np.finfo(np.float64).tiny


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def torch_environment() -> dict:
    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_count": int(torch.cuda.device_count()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }


def tangent_directions(seeds: list[int], device: torch.device) -> torch.Tensor:
    values = []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed + 1_200_000))
        direction = rng.normal(size=(PARAMS.channels, PARAMS.size, PARAMS.size))
        direction /= np.sqrt(np.mean(direction * direction))
        values.append(direction)
    return torch.tensor(np.stack(values), dtype=torch.float64, device=device)


def analytic_step_and_jvp(
    model: DirectTorchSemanticLenia,
    state: torch.Tensor,
    tangent: torch.Tensor,
    condition_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return T(state), DT(state) tangent, and nonsmooth-boundary diagnostics."""
    potential = model.potential(state)
    dpotential = model.potential(tangent)
    z = (potential - model.params.mu) / model.params.sigma
    exponential = torch.exp(-0.5 * z * z)
    signed = 2.0 * exponential - 1.0
    ds_du = -2.0 * exponential * (potential - model.params.mu) / (model.params.sigma**2)
    ds = ds_du * dpotential

    positive = torch.clamp_min(signed, 0.0)
    negative = torch.clamp_max(signed, 0.0)
    dpositive = torch.where(signed > 0.0, ds, torch.zeros_like(ds))
    dnegative = torch.where(signed < 0.0, ds, torch.zeros_like(ds))
    rms = torch.sqrt(torch.mean(negative * negative, dim=(-2, -1), keepdim=True))
    safe_rms = torch.clamp_min(rms, torch.finfo(state.dtype).tiny)
    dr = torch.mean(negative * dnegative, dim=(-2, -1), keepdim=True) / safe_rms
    dr = torch.where(rms > 0.0, dr, torch.zeros_like(dr))

    full_force = signed
    attraction_force = positive
    sham_force = positive - rms
    full_dforce = ds
    attraction_dforce = dpositive
    sham_dforce = dpositive - dr

    codes = condition_codes.view(-1, 1, 1, 1)
    force = torch.where(codes == 0, full_force, torch.where(codes == 1, attraction_force, sham_force))
    dforce = torch.where(codes == 0, full_dforce, torch.where(codes == 1, attraction_dforce, sham_dforce))
    preclip = state + model.params.dt * force
    dpreclip = tangent + model.params.dt * dforce
    active = (preclip > 0.0) & (preclip < 1.0)
    next_state = torch.clamp(preclip, 0.0, 1.0)
    next_tangent = torch.where(active, dpreclip, torch.zeros_like(dpreclip))
    diagnostics = {
        "clip_active_fraction": active.to(torch.float64).mean(dim=(1, 2, 3)),
        "growth_kink_count": (signed == 0.0).sum(dim=(1, 2, 3)).to(torch.int64),
        "clip_kink_count": ((preclip == 0.0) | (preclip == 1.0)).sum(dim=(1, 2, 3)).to(torch.int64),
    }
    return next_state, next_tangent, diagnostics


def run_oracle(device: torch.device) -> dict:
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    comparisons = []
    for oracle_seed in ORACLE_SEEDS:
        rng = np.random.Generator(np.random.PCG64(oracle_seed))
        state_np = 0.05 + 0.40 * rng.random((1, PARAMS.channels, PARAMS.size, PARAMS.size))
        tangent_np = rng.normal(size=state_np.shape)
        tangent_np /= np.sqrt(np.mean(tangent_np * tangent_np))
        state = torch.tensor(state_np, dtype=torch.float64, device=device)
        tangent = torch.tensor(tangent_np, dtype=torch.float64, device=device)
        for code, condition in enumerate(CONDITIONS):
            codes = torch.tensor([code], dtype=torch.int64, device=device)
            analytic_state, analytic_jvp, _ = analytic_step_and_jvp(model, state, tangent, codes)
            automatic_state, automatic_jvp = torch.autograd.functional.jvp(
                lambda value: model.step(value, codes),
                state,
                tangent,
                create_graph=False,
                strict=True,
            )
            difference = analytic_jvp - automatic_jvp
            comparisons.append(
                {
                    "oracle_seed": oracle_seed,
                    "condition": condition,
                    "state_max_abs_difference": float(torch.max(torch.abs(analytic_state - automatic_state)).cpu()),
                    "jvp_max_abs_difference": float(torch.max(torch.abs(difference)).cpu()),
                    "jvp_rms_difference": float(torch.sqrt(torch.mean(difference * difference)).cpu()),
                    "finite": bool(
                        torch.all(torch.isfinite(analytic_state))
                        and torch.all(torch.isfinite(analytic_jvp))
                        and torch.all(torch.isfinite(automatic_jvp))
                    ),
                }
            )
    maximum_state = max(row["state_max_abs_difference"] for row in comparisons)
    maximum_jvp = max(row["jvp_max_abs_difference"] for row in comparisons)
    maximum_rms = max(row["jvp_rms_difference"] for row in comparisons)
    gates = {
        "twelve_comparisons": len(comparisons) == 12,
        "all_finite": all(row["finite"] for row in comparisons),
        "state_max_le_1e_14": maximum_state <= 1e-14,
        "jvp_max_le_1e_10": maximum_jvp <= 1e-10,
        "jvp_rms_le_1e_11": maximum_rms <= 1e-11,
    }
    return {
        "comparisons": comparisons,
        "maximum_state_abs_difference": maximum_state,
        "maximum_jvp_abs_difference": maximum_jvp,
        "maximum_jvp_rms_difference": maximum_rms,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def run_trajectories(device: torch.device, calibration: dict[str, np.ndarray]) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    state = initial_states(model, SEEDS)
    full_codes = torch.zeros(len(SEEDS), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN):
            state = model.step(state, full_codes)

        trajectories = len(SEEDS) * len(CONDITIONS)
        primary = state[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape(
            trajectories, PARAMS.channels, PARAMS.size, PARAMS.size
        ).clone()
        codes = torch.arange(len(CONDITIONS), dtype=torch.int64, device=device).repeat(len(SEEDS))
        directions = tangent_directions(SEEDS, device)
        tangent = directions[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape_as(primary).clone()

        samples = STEPS // SAMPLE_EVERY
        logs = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        masses = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        variances = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        boundaries = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        active_fractions = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        growth_kinks = torch.empty((STEPS, trajectories), dtype=torch.int64, device=device)
        clip_kinks = torch.empty((STEPS, trajectories), dtype=torch.int64, device=device)
        zero_norms = torch.zeros(trajectories, dtype=torch.int64, device=device)
        features = torch.empty((samples, trajectories, 192), dtype=torch.float64, device=device)
        sample_index = 0

        for step_index in range(STEPS):
            next_state, next_tangent, diagnostics = analytic_step_and_jvp(model, primary, tangent, codes)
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

            masses[step_index] = primary.mean(dim=(1, 2, 3))
            variances[step_index] = torch.var(primary, dim=(-2, -1), correction=0).mean(dim=1)
            boundaries[step_index] = ((primary <= 0.0) | (primary >= 1.0)).to(torch.float64).mean(dim=(1, 2, 3))
            active_fractions[step_index] = diagnostics["clip_active_fraction"]
            growth_kinks[step_index] = diagnostics["growth_kink_count"]
            clip_kinks[step_index] = diagnostics["clip_kink_count"]
            if step_index % SAMPLE_EVERY == 0:
                features[sample_index] = block_features_batch(primary)
                sample_index += 1

    logs_np = logs.cpu().numpy()
    masses_np = masses.cpu().numpy()
    variances_np = variances.cpu().numpy()
    boundaries_np = boundaries.cpu().numpy()
    active_np = active_fractions.cpu().numpy()
    growth_kinks_np = growth_kinks.cpu().numpy()
    clip_kinks_np = clip_kinks.cpu().numpy()
    zero_np = zero_norms.cpu().numpy()
    features_np = features.cpu().numpy()
    projections_np = np.einsum(
        "tbf,kf->tbk",
        features_np - calibration["mean"][None, None, :],
        calibration["basis"] / calibration["scale"][:, None],
        optimize=True,
    )

    records = []
    half = STEPS // 2
    index = 0
    for seed in SEEDS:
        for condition in CONDITIONS:
            recurrence = recurrence_metrics(projections_np[:, index, :], float(calibration["recurrence_threshold"]))
            checkpoints = {str(point): float(np.mean(logs_np[:point, index])) for point in CHECKPOINTS}
            records.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "finite": bool(
                        np.all(np.isfinite(logs_np[:, index])) and np.all(np.isfinite(features_np[:, index, :]))
                    ),
                    "range_min": float(primary[index].min().cpu()),
                    "range_max": float(primary[index].max().cpu()),
                    "mean_activity": float(np.mean(masses_np[:, index])),
                    "mean_spatial_variance": float(np.mean(variances_np[:, index])),
                    "mean_boundary_fraction": float(np.mean(boundaries_np[:, index])),
                    "mean_clip_active_fraction": float(np.mean(active_np[:, index])),
                    "growth_kink_count": int(np.sum(growth_kinks_np[:, index])),
                    "clip_kink_count": int(np.sum(clip_kinks_np[:, index])),
                    "zero_tangent_norm_count": int(zero_np[index]),
                    "tangent_lyapunov_per_step": float(np.mean(logs_np[:, index])),
                    "tangent_lyapunov_first_half": float(np.mean(logs_np[:half, index])),
                    "tangent_lyapunov_second_half": float(np.mean(logs_np[half:, index])),
                    "checkpoint_lle": checkpoints,
                    "spectral_entropy": spectral_entropy(masses_np[:, index]),
                    "near_periodic": near_periodic(features_np[:, index, :]),
                    "recurrence": recurrence,
                }
            )
            index += 1

    arrays = {
        "tangent_log_growth": logs_np.astype(np.float32),
        "mass": masses_np.astype(np.float32),
        "pca_ekg": projections_np.astype(np.float32),
        "features": features_np.astype(np.float32),
        "clip_active_fraction": active_np.astype(np.float32),
        "seed": np.repeat(np.asarray(SEEDS, dtype=np.int64), len(CONDITIONS)),
        "condition_code": np.tile(np.arange(len(CONDITIONS), dtype=np.int8), len(SEEDS)),
    }
    diagnostics = {
        "all_initial_tangent_rms_one": bool(
            torch.allclose(
                torch.sqrt(torch.mean(directions * directions, dim=(1, 2, 3))),
                torch.ones(len(SEEDS), dtype=torch.float64, device=device),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "total_growth_kinks": int(growth_kinks_np.sum()),
        "total_clip_kinks": int(clip_kinks_np.sum()),
        "total_zero_tangent_norms": int(zero_np.sum()),
    }
    return records, arrays, diagnostics


def summarize(rows: list[dict], seed: int) -> dict:
    lle = np.asarray([row["tangent_lyapunov_per_step"] for row in rows], dtype=np.float64)
    technical = [
        row["finite"]
        and row["range_min"] >= 0.0
        and row["range_max"] <= 1.0
        and 0.02 <= row["mean_activity"] <= 0.98
        and row["mean_spatial_variance"] >= 1e-5
        and row["mean_boundary_fraction"] < 0.98
        for row in rows
    ]
    checkpoint = {
        str(point): {
            "median_lle": float(np.median([row["checkpoint_lle"][str(point)] for row in rows])),
            "positive_lle_n": int(sum(row["checkpoint_lle"][str(point)] > 0.002 for row in rows)),
        }
        for point in CHECKPOINTS
    }
    return {
        "n": len(rows),
        "technical_n": int(sum(technical)),
        "positive_lle_n": int(np.count_nonzero(lle > 0.002)),
        "median_lle": float(np.median(lle)),
        "median_lle_bootstrap_95ci": bootstrap_interval(lle, seed, statistic="median"),
        "median_half_difference": float(
            np.median(
                [abs(row["tangent_lyapunov_first_half"] - row["tangent_lyapunov_second_half"]) for row in rows]
            )
        ),
        "near_periodic_n": int(sum(row["near_periodic"] for row in rows)),
        "recurrence_event_n": int(sum(row["recurrence"]["events"] > 0 for row in rows)),
        "median_recurrence_rate": float(np.median([row["recurrence"]["rate"] for row in rows])),
        "median_spectral_entropy": float(np.median([row["spectral_entropy"] for row in rows])),
        "checkpoint": checkpoint,
        "total_zero_tangent_norms": int(sum(row["zero_tangent_norm_count"] for row in rows)),
    }


def evaluate(records: list[dict]) -> dict:
    indexed = {
        condition: {row["seed"]: row for row in records if row["condition"] == condition} for condition in CONDITIONS
    }
    summaries = {
        condition: summarize([indexed[condition][seed] for seed in SEEDS], 333000 + CONDITIONS.index(condition))
        for condition in CONDITIONS
    }
    full = summaries["full"]
    full_gates = {
        "technical_at_least_14": full["technical_n"] >= 14,
        "positive_lle_at_least_14": full["positive_lle_n"] >= 14,
        "median_lle_gt_0_01": full["median_lle"] > 0.01,
        "lle_ci_lower_gt_0_002": full["median_lle_bootstrap_95ci"][0] > 0.002,
        "checkpoint_1024_positive_at_least_14": full["checkpoint"]["1024"]["positive_lle_n"] >= 14,
        "checkpoint_2048_positive_at_least_14": full["checkpoint"]["2048"]["positive_lle_n"] >= 14,
        "checkpoint_4096_positive_at_least_14": full["checkpoint"]["4096"]["positive_lle_n"] >= 14,
        "median_half_difference_le_0_04": full["median_half_difference"] <= 0.04,
        "near_periodic_at_most_2": full["near_periodic_n"] <= 2,
        "recurrence_event_at_least_14": full["recurrence_event_n"] >= 14,
    }
    contrasts = {}
    for comparator_index, comparator in enumerate(("attraction_only", "norm_matched_sham")):
        differences = np.asarray(
            [
                indexed["full"][seed]["tangent_lyapunov_per_step"]
                - indexed[comparator][seed]["tangent_lyapunov_per_step"]
                for seed in SEEDS
            ],
            dtype=np.float64,
        )
        contrasts[comparator] = {
            "mean_paired_lle_difference": float(np.mean(differences)),
            "paired_lle_difference_bootstrap_95ci": bootstrap_interval(
                differences, 334000 + comparator_index, statistic="mean"
            ),
        }
    attraction = summaries["attraction_only"]
    sham = summaries["norm_matched_sham"]
    repulsion_gates = {
        "attraction_positive_lle_at_most_2": attraction["positive_lle_n"] <= 2,
        "attraction_ci_upper_le_0_002": attraction["median_lle_bootstrap_95ci"][1] <= 0.002,
        "attraction_near_periodic_at_least_14": attraction["near_periodic_n"] >= 14,
        "sham_positive_lle_at_most_2": sham["positive_lle_n"] <= 2,
        "sham_ci_upper_le_0_002": sham["median_lle_bootstrap_95ci"][1] <= 0.002,
        "sham_near_periodic_at_least_14": sham["near_periodic_n"] >= 14,
        "full_minus_attraction_mean_ge_0_05": contrasts["attraction_only"]["mean_paired_lle_difference"] >= 0.05,
        "full_minus_attraction_ci_lower_gt_0_02": contrasts["attraction_only"]["paired_lle_difference_bootstrap_95ci"][0]
        > 0.02,
        "full_minus_sham_mean_ge_0_05": contrasts["norm_matched_sham"]["mean_paired_lle_difference"] >= 0.05,
        "full_minus_sham_ci_lower_gt_0_02": contrasts["norm_matched_sham"]["paired_lle_difference_bootstrap_95ci"][0]
        > 0.02,
    }
    return {
        "summaries": summaries,
        "contrasts": contrasts,
        "full_tangent_chaos_gates": full_gates,
        "full_tangent_chaos_supported": bool(all(full_gates.values())),
        "repulsion_necessity_gates": repulsion_gates,
        "repulsion_necessity_supported": bool(all(repulsion_gates.values())),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    device = torch.device("cuda:0")
    oracle = run_oracle(device)
    if not oracle["passed"]:
        raise RuntimeError(f"analytic JVP oracle failed: {oracle['gates']}")

    OUTPUT.mkdir(parents=True)
    parts = OUTPUT / "parts"
    parts.mkdir()
    source = Path(__file__).resolve()
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(source),
        "model_source_sha256": sha256(MODEL_SOURCE),
        "calibration_sha256": sha256(CALIBRATION),
        "parameter_source_sha256": sha256(PARAMETER_SOURCE),
        "n3_reference_result_sha256": sha256(N3_RESULT),
        "params": PARAMS.to_dict(),
        "seeds": SEEDS,
        "oracle_seeds": ORACLE_SEEDS,
        "conditions": CONDITIONS,
        "dtype": "fp64",
        "steps": STEPS,
        "burn_in": BURN_IN,
        "sample_every": SAMPLE_EVERY,
        "checkpoints": CHECKPOINTS,
        "expected_trajectory_count": 48,
        "estimator": "analytic tangent JVP with per-step RMS renormalization",
        "clip_derivative_convention": "1 if 0<preclip<1 else 0",
        "growth_kink_convention": "strict signed>0 and signed<0; derivative 0 at signed==0",
        "model_forward": 0,
        "network": 0,
        "download": 0,
        "package_change": 0,
        "paid_cost_jpy": 0,
        "environment": torch_environment(),
    }
    write_json(OUTPUT / "run_lock.json", lock)
    write_json(OUTPUT / "technical_oracle.json", oracle)

    torch.cuda.reset_peak_memory_stats(device)
    calibration = load_calibration()
    started = time.perf_counter()
    records, arrays, diagnostics = run_trajectories(device, calibration)
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device))
    part = parts / "fp64_tangent_trajectories.npz"
    np.savez_compressed(part, **arrays)
    evaluation = evaluate(records)
    technical_gates = {
        "oracle_passed": oracle["passed"],
        "trajectory_count_exact_48": len(records) == 48,
        "all_finite": all(row["finite"] for row in records),
        "all_ranges_valid": all(row["range_min"] >= 0.0 and row["range_max"] <= 1.0 for row in records),
        "initial_tangent_rms_one": diagnostics["all_initial_tangent_rms_one"],
        "peak_memory_at_most_8_gib": peak <= 8 * 1024**3,
        "model_forward_zero": True,
        "network_zero": True,
        "paid_cost_zero": True,
    }
    technical_complete = bool(all(technical_gates.values()))
    supported = bool(
        technical_complete
        and evaluation["full_tangent_chaos_supported"]
        and evaluation["repulsion_necessity_supported"]
    )
    result = {
        "run_id": RUN_ID,
        "technical_complete": technical_complete,
        "technical_gates": technical_gates,
        "technical_oracle": oracle,
        "trajectory_count": len(records),
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": peak,
        "diagnostics": diagnostics,
        "evaluation": evaluation,
        "finite_perturbation_reference": {
            "run_id": "SL8B-AV3N3-CLIP-AWARE-PRECISION-CONFIRM-20260905-001",
            "fp64_full_median_lle": 0.10765849331873878,
            "tangent_full_median_lle": evaluation["summaries"]["full"]["median_lle"],
            "absolute_median_difference": abs(
                evaluation["summaries"]["full"]["median_lle"] - 0.10765849331873878
            ),
            "secondary_only": True,
        },
        "part_sha256": sha256(part),
        "records": records,
        "tangent_lle_repulsion_confirmation_supported": supported,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {
            "run_id": RUN_ID,
            "status": "complete",
            "tangent_lle_repulsion_confirmation_supported": supported,
        },
    )
    print(json.dumps({"run_id": RUN_ID, "supported": supported, "elapsed_seconds": elapsed}, indent=2))


if __name__ == "__main__":
    main()
