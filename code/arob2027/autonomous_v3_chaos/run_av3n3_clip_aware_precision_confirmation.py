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
    run_oracle,
    spectral_entropy,
    torch_environment,
)


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3N3-CLIP-AWARE-PRECISION-CONFIRM-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3N3_CLIP_AWARE_PRECISION_CONFIRMATION_PREREG_20260905_JA.md"
UPSTREAM_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
N1_RESULT = ROOT / "runs" / "SL8B-AV3N1-TORCH-DIRECT-PRECISION-REPLICATION-20260905-001" / "result.json"
N2_RESULT = ROOT / "runs" / "SL8B-AV3N2-EPSILON-SCALE-DIAGNOSTIC-20260905-001" / "result.json"
CALIBRATION = ROOT / "runs" / "SL8B-AV3B-PCA-EKG-CALIBRATION-20260827-001" / "pca_ekg_calibration.npz"
SEEDS = list(range(325000, 325016))
CONDITIONS = ["full", "attraction_only", "norm_matched_sham"]
DTYPES = {"fp64": torch.float64, "fp32": torch.float32}
EPSILON = 3e-6
BURN_IN = 512
STEPS = 2048
SAMPLE_EVERY = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def directions_for_seeds(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    values = []
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed + 900_000))
        direction = rng.normal(size=(PARAMS.channels, PARAMS.size, PARAMS.size))
        direction /= np.sqrt(np.mean(direction * direction))
        values.append(direction)
    return torch.tensor(np.stack(values), dtype=dtype, device=device)


def clip_aware_partner(primary: torch.Tensor, direction: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    direction_rms = torch.sqrt(torch.mean(direction * direction, dim=(1, 2, 3)))
    active = torch.isfinite(direction_rms) & (direction_rms > 0)
    safe_rms = torch.where(active, direction_rms, torch.ones_like(direction_rms))
    unit = direction / safe_rms[:, None, None, None]
    low = torch.zeros_like(direction_rms)
    high = torch.full_like(direction_rms, 2.0 * epsilon)

    for _ in range(8):
        candidate = torch.clamp(primary + high[:, None, None, None] * unit, 0.0, 1.0)
        achieved = torch.sqrt(torch.mean((candidate - primary) ** 2, dim=(1, 2, 3)))
        needs_more = active & (achieved < epsilon)
        high = torch.where(needs_more, high * 2.0, high)

    for _ in range(28):
        middle = (low + high) * 0.5
        candidate = torch.clamp(primary + middle[:, None, None, None] * unit, 0.0, 1.0)
        achieved = torch.sqrt(torch.mean((candidate - primary) ** 2, dim=(1, 2, 3)))
        below = active & (achieved < epsilon)
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)

    scale = (low + high) * 0.5
    partner = torch.clamp(primary + scale[:, None, None, None] * unit, 0.0, 1.0)
    partner = torch.where(active[:, None, None, None], partner, primary)
    realized = torch.sqrt(torch.mean((partner - primary) ** 2, dim=(1, 2, 3)))
    return partner, realized, active


def prepare_dtype(dtype_name: str, dtype: torch.dtype, device: torch.device) -> dict:
    model = DirectTorchSemanticLenia(PARAMS, dtype, device)
    base = initial_states(model, SEEDS)
    full_codes = torch.zeros(len(SEEDS), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN):
            base = model.step(base, full_codes)
        primary = base[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape(-1, PARAMS.channels, PARAMS.size, PARAMS.size).clone()
        codes = torch.arange(len(CONDITIONS), dtype=torch.int64, device=device).repeat(len(SEEDS))
        base_directions = directions_for_seeds(dtype, device)
        directions = base_directions[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape_as(primary).clone()
        partner, realized, active = clip_aware_partner(primary, directions, EPSILON)
    ratio = (realized / EPSILON).detach().cpu().numpy().astype(np.float64)
    return {
        "dtype_name": dtype_name,
        "dtype": dtype,
        "model": model,
        "primary": primary,
        "partner": partner,
        "codes": codes,
        "initial_ratio": ratio,
        "initial_active": active.detach().cpu().numpy(),
    }


def run_prepared(prepared: dict, calibration: dict) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    dtype_name = prepared["dtype_name"]
    model = prepared["model"]
    primary = prepared["primary"]
    partner = prepared["partner"]
    codes = prepared["codes"]
    device = primary.device
    trajectories = primary.shape[0]
    samples = STEPS // SAMPLE_EVERY
    logs = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
    masses = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
    spatial_variances = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
    boundary_fractions = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
    renorm_ratio = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
    active_history = torch.empty((STEPS, trajectories), dtype=torch.bool, device=device)
    features = torch.empty((samples, trajectories, 192), dtype=prepared["dtype"], device=device)
    floor_log = float(np.log(1e-300 / EPSILON))
    sample_index = 0

    with torch.inference_mode():
        for step_index in range(STEPS):
            combined = torch.cat([primary, partner], dim=0)
            combined_codes = torch.cat([codes, codes], dim=0)
            next_combined = model.step(combined, combined_codes)
            primary_next, partner_next = next_combined.chunk(2, dim=0)
            difference = partner_next - primary_next
            distance = torch.sqrt(torch.mean(difference * difference, dim=(1, 2, 3)))
            valid = torch.isfinite(distance) & (distance > 0)
            step_logs = torch.full((trajectories,), floor_log, dtype=torch.float64, device=device)
            step_logs[valid] = torch.log(distance[valid].to(torch.float64) / EPSILON)
            logs[step_index] = step_logs
            partner, achieved, active = clip_aware_partner(primary_next, difference, EPSILON)
            primary = primary_next
            renorm_ratio[step_index] = (achieved / EPSILON).to(torch.float64)
            active_history[step_index] = active
            masses[step_index] = primary.mean(dim=(1, 2, 3)).to(torch.float64)
            spatial_variances[step_index] = torch.var(primary, dim=(-2, -1), correction=0).mean(dim=1).to(torch.float64)
            boundary_fractions[step_index] = ((primary < 1e-8) | (primary > 1.0 - 1e-8)).to(torch.float64).mean(dim=(1, 2, 3))
            if step_index % SAMPLE_EVERY == 0:
                features[sample_index] = block_features_batch(primary)
                sample_index += 1

    logs_np = logs.detach().cpu().numpy()
    masses_np = masses.detach().cpu().numpy()
    variance_np = spatial_variances.detach().cpu().numpy()
    boundary_np = boundary_fractions.detach().cpu().numpy()
    renorm_np = renorm_ratio.detach().cpu().numpy()
    active_np = active_history.detach().cpu().numpy()
    features_np = features.detach().cpu().numpy().astype(np.float64)
    centered = features_np - calibration["mean"][None, None, :]
    projections_np = np.einsum("tbf,kf->tbk", centered, calibration["basis"], optimize=True)
    projections_np /= calibration["scale"][None, None, :]

    records = []
    half = STEPS // 2
    index = 0
    for seed in SEEDS:
        for condition in CONDITIONS:
            feature = features_np[:, index, :]
            projection = projections_np[:, index, :]
            recurrence = recurrence_metrics(projection, float(calibration["recurrence_threshold"]))
            active_ratios = renorm_np[:, index][active_np[:, index]]
            records.append(
                {
                    "dtype": dtype_name,
                    "seed": seed,
                    "condition": condition,
                    "finite": bool(np.all(np.isfinite(logs_np[:, index])) and np.all(np.isfinite(feature))),
                    "range_min": float(primary[index].min().detach().cpu()),
                    "range_max": float(primary[index].max().detach().cpu()),
                    "mean_activity": float(np.mean(masses_np[:, index])),
                    "mean_spatial_variance": float(np.mean(variance_np[:, index])),
                    "mean_boundary_fraction": float(np.mean(boundary_np[:, index])),
                    "initial_perturbation_ratio": float(prepared["initial_ratio"][index]),
                    "lyapunov_per_step": float(np.mean(logs_np[:, index])),
                    "lyapunov_first_half": float(np.mean(logs_np[:half, index])),
                    "lyapunov_second_half": float(np.mean(logs_np[half:, index])),
                    "spectral_entropy": spectral_entropy(masses_np[:, index]),
                    "near_periodic": near_periodic(feature),
                    "recurrence": recurrence,
                    "renorm_active_fraction": float(np.mean(active_np[:, index])),
                    "renorm_ratio_min_active": float(np.min(active_ratios)) if active_ratios.size else None,
                    "renorm_ratio_max_active": float(np.max(active_ratios)) if active_ratios.size else None,
                }
            )
            index += 1
    arrays = {
        "log_growth": logs_np.astype(np.float32),
        "mass": masses_np.astype(np.float32),
        "pca_ekg": projections_np.astype(np.float32),
        "features": features_np.astype(np.float32),
        "renorm_ratio": renorm_np.astype(np.float32),
        "renorm_active": active_np.astype(np.uint8),
        "seed": np.repeat(np.asarray(SEEDS, dtype=np.int64), len(CONDITIONS)),
        "condition_code": np.tile(np.arange(len(CONDITIONS), dtype=np.int8), len(SEEDS)),
    }
    full_indices = [i for i, row in enumerate(records) if row["condition"] == "full"]
    full_active_ratios = np.concatenate([renorm_np[:, i][active_np[:, i]] for i in full_indices])
    technical = {
        "initial_ratio_min": float(np.min(prepared["initial_ratio"])),
        "initial_ratio_max": float(np.max(prepared["initial_ratio"])),
        "initial_ratio_all_0_995_1_005": bool(np.all((prepared["initial_ratio"] >= 0.995) & (prepared["initial_ratio"] <= 1.005))),
        "full_renorm_ratio_min_active": float(np.min(full_active_ratios)),
        "full_renorm_ratio_max_active": float(np.max(full_active_ratios)),
        "full_renorm_ratio_all_0_995_1_005": bool(np.all((full_active_ratios >= 0.995) & (full_active_ratios <= 1.005))),
    }
    return records, arrays, technical


def summarize(rows: list[dict], seed: int) -> dict:
    lle = np.asarray([row["lyapunov_per_step"] for row in rows], dtype=np.float64)
    technical = [
        row["finite"]
        and row["range_min"] >= 0.0
        and row["range_max"] <= 1.0
        and 0.02 <= row["mean_activity"] <= 0.98
        and row["mean_spatial_variance"] >= 1e-5
        and row["mean_boundary_fraction"] < 0.98
        for row in rows
    ]
    return {
        "n": len(rows),
        "technical_n": int(sum(technical)),
        "positive_lle_n": int(np.count_nonzero(lle > 0.002)),
        "median_lle": float(np.median(lle)),
        "median_lle_bootstrap_95ci": bootstrap_interval(lle, seed, statistic="median"),
        "median_half_difference": float(np.median([abs(row["lyapunov_first_half"] - row["lyapunov_second_half"]) for row in rows])),
        "near_periodic_n": int(sum(row["near_periodic"] for row in rows)),
        "median_spectral_entropy": float(np.median([row["spectral_entropy"] for row in rows])),
        "recurrence_event_n": int(sum(row["recurrence"]["events"] > 0 for row in rows)),
        "median_recurrence_rate": float(np.median([row["recurrence"]["rate"] for row in rows])),
    }


def evaluate_dtype(dtype_name: str, records: list[dict]) -> dict:
    indexed = {condition: {row["seed"]: row for row in records if row["condition"] == condition} for condition in CONDITIONS}
    offset = 0 if dtype_name == "fp64" else 100
    summaries = {
        condition: summarize([indexed[condition][seed] for seed in SEEDS], 328000 + offset + i)
        for i, condition in enumerate(CONDITIONS)
    }
    full = summaries["full"]
    full_gates = {
        "technical_at_least_14": full["technical_n"] >= 14,
        "positive_lle_at_least_14": full["positive_lle_n"] >= 14,
        "median_lle_gt_0_01": full["median_lle"] > 0.01,
        "lle_ci_lower_gt_0_002": full["median_lle_bootstrap_95ci"][0] > 0.002,
        "median_half_difference_le_0_04": full["median_half_difference"] <= 0.04,
        "near_periodic_at_most_2": full["near_periodic_n"] <= 2,
        "median_spectral_entropy_ge_0_50": full["median_spectral_entropy"] >= 0.50,
        "recurrence_event_at_least_14": full["recurrence_event_n"] >= 14,
        "median_recurrence_rate_in_0_005_0_20": 0.005 <= full["median_recurrence_rate"] <= 0.20,
    }
    contrasts = {}
    for comparator_index, comparator in enumerate(("attraction_only", "norm_matched_sham")):
        differences = np.asarray(
            [indexed["full"][seed]["lyapunov_per_step"] - indexed[comparator][seed]["lyapunov_per_step"] for seed in SEEDS]
        )
        contrasts[comparator] = {
            "mean_paired_lle_difference": float(np.mean(differences)),
            "paired_lle_difference_bootstrap_95ci": bootstrap_interval(differences, 329000 + offset + comparator_index),
        }
    attraction = summaries["attraction_only"]
    sham = summaries["norm_matched_sham"]
    repulsion_gates = {
        "attraction_positive_lle_at_most_2": attraction["positive_lle_n"] <= 2,
        "attraction_lle_ci_upper_le_0_002": attraction["median_lle_bootstrap_95ci"][1] <= 0.002,
        "sham_positive_lle_at_most_2": sham["positive_lle_n"] <= 2,
        "sham_lle_ci_upper_le_0_002": sham["median_lle_bootstrap_95ci"][1] <= 0.002,
        "full_minus_attraction_mean_ge_0_05": contrasts["attraction_only"]["mean_paired_lle_difference"] >= 0.05,
        "full_minus_attraction_ci_lower_gt_0_02": contrasts["attraction_only"]["paired_lle_difference_bootstrap_95ci"][0] > 0.02,
        "full_minus_sham_mean_ge_0_05": contrasts["norm_matched_sham"]["mean_paired_lle_difference"] >= 0.05,
        "full_minus_sham_ci_lower_gt_0_02": contrasts["norm_matched_sham"]["paired_lle_difference_bootstrap_95ci"][0] > 0.02,
        "attraction_near_periodic_at_least_14": attraction["near_periodic_n"] >= 14,
        "sham_near_periodic_at_least_14": sham["near_periodic_n"] >= 14,
    }
    return {
        "summaries": summaries,
        "contrasts": contrasts,
        "full_chaos_core_gates": full_gates,
        "full_chaos_core_supported": bool(all(full_gates.values())),
        "repulsion_necessity_gates": repulsion_gates,
        "repulsion_necessity_supported": bool(all(repulsion_gates.values())),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    oracle = run_oracle(device)
    if not oracle["passed"]:
        raise RuntimeError("one-step oracle failed")

    prepared = {name: prepare_dtype(name, dtype, device) for name, dtype in DTYPES.items()}
    initial_gates = {
        name: bool(np.all((item["initial_ratio"] >= 0.995) & (item["initial_ratio"] <= 1.005)))
        for name, item in prepared.items()
    }
    if not all(initial_gates.values()):
        raise RuntimeError(f"initial clip-aware perturbation gate failed: {initial_gates}")

    OUTPUT.mkdir(parents=True)
    parts = OUTPUT / "parts"
    parts.mkdir()
    source = Path(__file__).resolve()
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "independent_confirmation_after_exploratory_epsilon_selection",
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(source),
        "upstream_source_sha256": sha256(UPSTREAM_SOURCE),
        "n1_result_sha256": sha256(N1_RESULT),
        "n2_result_sha256": sha256(N2_RESULT),
        "calibration_sha256": sha256(CALIBRATION),
        "seeds": SEEDS,
        "conditions": CONDITIONS,
        "dtypes": list(DTYPES),
        "epsilon": EPSILON,
        "epsilon_selection": "smallest N2 epsilon with median_lle<0.002 and positive_lle_n<=2/16",
        "burn_in": BURN_IN,
        "steps": STEPS,
        "expected_trajectory_count": 96,
        "initial_perturbation_gates": initial_gates,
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
    all_records = []
    dtype_results = {}
    technical = {}
    part_hashes = {}
    for dtype_name in DTYPES:
        records, arrays, dtype_technical = run_prepared(prepared[dtype_name], calibration)
        part = parts / f"{dtype_name}_clip_aware_trajectories.npz"
        np.savez_compressed(part, **arrays)
        part_hashes[dtype_name] = sha256(part)
        technical[dtype_name] = dtype_technical
        all_records.extend(records)
        dtype_results[dtype_name] = evaluate_dtype(dtype_name, records)

    peak = int(torch.cuda.max_memory_allocated(device))
    technical_gates = {
        "oracle_passed": oracle["passed"],
        "initial_fp64_ratio_passed": initial_gates["fp64"],
        "initial_fp32_ratio_passed": initial_gates["fp32"],
        "full_fp64_renorm_ratio_passed": technical["fp64"]["full_renorm_ratio_all_0_995_1_005"],
        "full_fp32_renorm_ratio_passed": technical["fp32"]["full_renorm_ratio_all_0_995_1_005"],
        "trajectory_count_exact_96": len(all_records) == 96,
        "all_finite": all(row["finite"] for row in all_records),
        "all_ranges_valid": all(row["range_min"] >= 0.0 and row["range_max"] <= 1.0 for row in all_records),
        "peak_memory_at_most_8_gib": peak <= 8 * 1024**3,
        "model_forward_zero": True,
        "paid_cost_zero": True,
    }
    supported = bool(
        all(technical_gates.values())
        and all(dtype_results[name]["full_chaos_core_supported"] for name in DTYPES)
        and all(dtype_results[name]["repulsion_necessity_supported"] for name in DTYPES)
    )
    result = {
        "run_id": RUN_ID,
        "technical_complete": bool(all(technical_gates.values())),
        "technical_gates": technical_gates,
        "technical_oracle": oracle,
        "dtype_technical": technical,
        "dtype_results": dtype_results,
        "trajectory_count": len(all_records),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": peak,
        "part_sha256": part_hashes,
        "records": all_records,
        "clip_aware_cross_backend_precision_replication_supported": supported,
        "does_not_reclassify_v3n1": True,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(OUTPUT / "complete.json", {"run_id": RUN_ID, "status": "complete", "supported": supported})
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
