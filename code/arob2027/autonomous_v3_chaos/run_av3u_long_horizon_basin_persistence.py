from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import (
    PARAMS,
    DirectTorchSemanticLenia,
    block_features_batch,
    initial_states,
)
from run_av3o_tangent_lle_confirmation import analytic_step_and_jvp, tangent_directions


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3U_LONG_HORIZON_BASIN_PERSISTENCE_PREREG_20260906_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
JVP_SOURCE = Path(__file__).with_name("run_av3o_tangent_lle_confirmation.py")
V3T_RESULT = ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json"

SEEDS = list(range(330_000, 330_016))
PERTURBATIONS = (1e-7, 1e-3)
BURN_IN = 512
STEPS = 32_768
SAMPLE_EVERY = 64
CHECKPOINTS = (4096, 8192, 16_384, 24_576, 32_768)
WINDOW_A = (16_384, 24_576)
WINDOW_B = (24_576, 32_768)
GROUPS = {"base": (0, 16), "neighbor_1e-7": (16, 32), "neighbor_1e-3": (32, 48)}
METRIC_NAMES = ("mass", "spatial_variance", "boundary_fraction")
TINY = np.finfo(np.float64).tiny


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_neighbors(base: torch.Tensor, epsilon: float, seeds: list[int], device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    values = []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed + 1_500_000))
        direction = rng.normal(size=(PARAMS.channels, PARAMS.size, PARAMS.size))
        direction /= np.sqrt(np.mean(direction * direction))
        values.append(direction)
    direction = torch.tensor(np.stack(values), dtype=torch.float64, device=device)
    neighbor = torch.clamp(base + epsilon * direction, 0.0, 1.0)
    actual = torch.sqrt(torch.mean((neighbor - base) ** 2, dim=(1, 2, 3))).detach().cpu().numpy()
    return neighbor, actual


def near_periodic_last(features: np.ndarray, threshold: float = 1e-10, theiler: int = 8) -> tuple[bool, float]:
    last = np.asarray(features[-128:], dtype=np.float64)
    minimum = math.inf
    for lag in range(theiler + 1, last.shape[0]):
        distances = np.sqrt(np.mean((last[lag:] - last[:-lag]) ** 2, axis=1))
        if distances.size:
            minimum = min(minimum, float(np.min(distances)))
    return bool(minimum < threshold), minimum


def recurrence_last(features: np.ndarray, threshold: float = 0.05, theiler: int = 16) -> dict:
    last = np.asarray(features[-256:], dtype=np.float64)
    events = 0
    comparisons = 0
    minimum = math.inf
    for index in range(last.shape[0]):
        start = index + theiler + 1
        if start >= last.shape[0]:
            continue
        distances = np.sqrt(np.mean((last[start:] - last[index]) ** 2, axis=1))
        events += int(np.count_nonzero(distances < threshold))
        comparisons += int(distances.size)
        minimum = min(minimum, float(np.min(distances)))
    return {
        "events": events,
        "comparisons": comparisons,
        "rate": events / comparisons if comparisons else 0.0,
        "minimum_rms": minimum if math.isfinite(minimum) else None,
    }


def relative_change(first: float, second: float) -> float:
    return abs(second - first) / max(abs(first), 1e-12)


def main() -> None:
    started = time.time()
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("v3-U preregistered local CUDA device is unavailable")
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "parts").mkdir()
    source = Path(__file__)
    device = torch.device("cuda")
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256_at_start": sha256(source),
        "model_source_sha256": sha256(MODEL_SOURCE),
        "jvp_source_sha256": sha256(JVP_SOURCE),
        "v3t_result_sha256": sha256(V3T_RESULT),
        "params": PARAMS.to_dict(),
        "seeds": SEEDS,
        "perturbation_rms_targets": list(PERTURBATIONS),
        "burn_in": BURN_IN,
        "steps": STEPS,
        "sample_every": SAMPLE_EVERY,
        "checkpoints": list(CHECKPOINTS),
        "device": torch.cuda.get_device_name(0),
        "dtype": "fp64",
        "network": 0,
        "download": 0,
        "package_change": 0,
        "model_forward": 0,
        "paid_cost_jpy": 0,
    }
    write_json(OUTPUT / "run_lock.json", lock)

    torch.cuda.reset_peak_memory_stats()
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    base0 = initial_states(model, SEEDS)
    near_small0, actual_small = make_neighbors(base0, PERTURBATIONS[0], SEEDS, device)
    near_large0, actual_large = make_neighbors(base0, PERTURBATIONS[1], SEEDS, device)
    all_initial = torch.cat((base0, near_small0, near_large0), dim=0)
    codes_all = torch.zeros(48, dtype=torch.int64, device=device)
    with torch.no_grad():
        for _ in range(BURN_IN):
            all_initial = model.step(all_initial, codes_all)
    base = all_initial[:16]
    neighbors = all_initial[16:]
    codes_base = torch.zeros(16, dtype=torch.int64, device=device)
    codes_neighbors = torch.zeros(32, dtype=torch.int64, device=device)
    tangent = tangent_directions(SEEDS, device)

    metrics = torch.empty((STEPS, 48, len(METRIC_NAMES)), dtype=torch.float32, device=device)
    logs = torch.empty((STEPS, 16), dtype=torch.float32, device=device)
    sample_count = STEPS // SAMPLE_EVERY
    features = torch.empty((sample_count, 48, 192), dtype=torch.float32, device=device)
    checkpoint_states = torch.empty((len(CHECKPOINTS), 48, 3, 32, 32), dtype=torch.float32, device=device)
    zero_tangent_norms = torch.zeros(16, dtype=torch.int64, device=device)
    checkpoint_index = 0
    global_min = torch.tensor(1.0, dtype=torch.float64, device=device)
    global_max = torch.tensor(0.0, dtype=torch.float64, device=device)

    with torch.no_grad():
        for step_index in range(STEPS):
            base, propagated, _ = analytic_step_and_jvp(model, base, tangent, codes_base)
            norms = torch.sqrt(torch.mean(propagated * propagated, dim=(1, 2, 3)))
            zero = (~torch.isfinite(norms)) | (norms <= 0.0)
            zero_tangent_norms += zero.to(torch.int64)
            safe = torch.where(zero, torch.ones_like(norms), norms)
            tangent = propagated / safe[:, None, None, None]
            tangent = torch.where(zero[:, None, None, None], torch.zeros_like(tangent), tangent)
            logs[step_index] = torch.log(torch.clamp_min(norms, TINY)).to(torch.float32)

            neighbors = model.step(neighbors, codes_neighbors)
            state = torch.cat((base, neighbors), dim=0)
            mass = state.mean(dim=(1, 2, 3))
            variance = torch.var(state, dim=(2, 3), unbiased=False).mean(dim=1)
            boundary = ((state < 1e-8) | (state > 1.0 - 1e-8)).to(torch.float64).mean(dim=(1, 2, 3))
            metrics[step_index, :, 0] = mass.to(torch.float32)
            metrics[step_index, :, 1] = variance.to(torch.float32)
            metrics[step_index, :, 2] = boundary.to(torch.float32)
            global_min = torch.minimum(global_min, state.min())
            global_max = torch.maximum(global_max, state.max())

            if (step_index + 1) % SAMPLE_EVERY == 0:
                features[(step_index + 1) // SAMPLE_EVERY - 1] = block_features_batch(state).to(torch.float32)
            if step_index + 1 == CHECKPOINTS[checkpoint_index]:
                checkpoint_states[checkpoint_index] = state.to(torch.float32)
                checkpoint_index += 1
                if checkpoint_index == len(CHECKPOINTS):
                    checkpoint_index = len(CHECKPOINTS) - 1

    torch.cuda.synchronize()
    metrics_np = metrics.cpu().numpy()
    logs_np = logs.cpu().numpy().astype(np.float64)
    features_np = features.cpu().numpy()
    checkpoints_np = checkpoint_states.cpu().numpy()
    zero_norms_np = zero_tangent_norms.cpu().numpy()
    final_state = torch.cat((base, neighbors), dim=0).cpu().numpy()
    peak_memory = int(torch.cuda.max_memory_allocated())

    cumulative_lle = {}
    for checkpoint in CHECKPOINTS:
        values = np.mean(logs_np[:checkpoint], axis=0)
        cumulative_lle[str(checkpoint)] = {
            "values": values.tolist(),
            "median": float(np.median(values)),
            "minimum": float(np.min(values)),
            "positive_count": int(np.count_nonzero(values > 0.0)),
        }

    escaped = np.any(~np.isfinite(metrics_np), axis=(0, 2)) | np.any(metrics_np[:, :, 0] < 1e-12, axis=0)
    escape_steps: list[int | None] = []
    for trajectory in range(48):
        hits = np.flatnonzero((metrics_np[:, trajectory, 0] < 1e-12) | ~np.isfinite(metrics_np[:, trajectory]).all(axis=1))
        escape_steps.append(int(hits[0] + 1) if hits.size else None)

    near_periodic = []
    minimum_periodic_distances = []
    recurrence = []
    for trajectory in range(48):
        periodic, minimum = near_periodic_last(features_np[:, trajectory])
        near_periodic.append(periodic)
        minimum_periodic_distances.append(minimum)
        recurrence.append(recurrence_last(features_np[:, trajectory]))

    stationarity = {}
    for metric_index, name in enumerate(METRIC_NAMES):
        first = float(np.median(metrics_np[WINDOW_A[0] : WINDOW_A[1], :, metric_index]))
        second = float(np.median(metrics_np[WINDOW_B[0] : WINDOW_B[1], :, metric_index]))
        stationarity[name] = {
            "window_a_median": first,
            "window_b_median": second,
            "relative_change": relative_change(first, second),
            "passes_10_percent": relative_change(first, second) <= 0.10,
        }

    last_summaries = np.mean(metrics_np[WINDOW_B[0] : WINDOW_B[1]], axis=0)
    robustness = []
    base_summary = last_summaries[:16]
    base_sd = np.std(base_summary, axis=0, ddof=1)
    for group_name, (start, stop) in GROUPS.items():
        if group_name == "base":
            continue
        for metric_index, metric_name in enumerate(METRIC_NAMES):
            difference = float(np.mean(last_summaries[start:stop, metric_index]) - np.mean(base_summary[:, metric_index]))
            standardized = difference / max(float(base_sd[metric_index]), 1e-12)
            robustness.append(
                {
                    "group": group_name,
                    "metric": metric_name,
                    "mean_difference": difference,
                    "base_between_seed_sd": float(base_sd[metric_index]),
                    "standardized_difference": standardized,
                    "passes_abs_le_1": abs(standardized) <= 1.0,
                }
            )
    maximum_robustness = max(abs(row["standardized_difference"]) for row in robustness)

    family_escape = []
    for family in range(16):
        indices = (family, family + 16, family + 32)
        family_escape.append(any(bool(escaped[index]) for index in indices))
    later_escape_families = 0
    for family in range(16):
        steps = [escape_steps[index] for index in (family, family + 16, family + 32)]
        if any(step is not None and step > STEPS // 2 for step in steps):
            later_escape_families += 1
    lost_positive = sum(
        cumulative_lle["16384"]["values"][index] > 0.0 and cumulative_lle["32768"]["values"][index] <= 0.0
        for index in range(16)
    )

    technical_gates = {
        "all_metrics_finite": bool(np.isfinite(metrics_np).all()),
        "all_features_finite": bool(np.isfinite(features_np).all()),
        "all_tangent_logs_finite": bool(np.isfinite(logs_np).all()),
        "zero_tangent_norm_count_zero": int(np.sum(zero_norms_np)) == 0,
        "state_range_valid": float(global_min.cpu()) >= 0.0 and float(global_max.cpu()) <= 1.0,
        "trajectory_count_48": metrics_np.shape[1] == 48,
        "independent_family_count_16": len(SEEDS) == 16,
        "checkpoint_count_5": checkpoints_np.shape[0] == 5,
        "network_zero": True,
        "model_forward_zero": True,
        "paid_cost_zero": True,
    }
    attractor_gates = {
        "technical_all": all(technical_gates.values()),
        "survival_48_of_48": int(np.count_nonzero(~escaped)) == 48,
        "nonperiodic_48_of_48": int(np.count_nonzero(~np.asarray(near_periodic))) == 48,
        "lle_positive_16_of_16_at_8192_16384_32768": all(cumulative_lle[str(cp)]["positive_count"] == 16 for cp in (8192, 16_384, 32_768)),
        "stationarity_all_three": all(row["passes_10_percent"] for row in stationarity.values()),
        "basin_robustness": maximum_robustness <= 1.0,
    }
    saddle_gates = {
        "four_families_escape_and_late_escape_present": sum(family_escape) >= 4 and later_escape_families > 0,
        "four_base_lle_lose_positivity": lost_positive >= 4,
    }
    if all(attractor_gates.values()):
        classification = "finite-horizon attractor evidence supported"
    elif any(saddle_gates.values()):
        classification = "finite-horizon saddle evidence supported"
    else:
        classification = "inconclusive"

    raw_path = OUTPUT / "parts" / "long_horizon_raw.npz"
    np.savez_compressed(
        raw_path,
        metrics=metrics_np,
        metric_names=np.asarray(METRIC_NAMES),
        tangent_log_growth=logs_np.astype(np.float32),
        features=features_np,
        checkpoint_states=checkpoints_np,
        final_state=final_state.astype(np.float32),
        seed=np.asarray(SEEDS, dtype=np.int64),
        actual_small_perturbation_rms=actual_small,
        actual_large_perturbation_rms=actual_large,
        zero_tangent_norms=zero_norms_np,
    )

    result = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": classification,
        "inputs": lock,
        "technical_gates": technical_gates,
        "attractor_evidence_gates": attractor_gates,
        "saddle_evidence_gates": saddle_gates,
        "survival": {
            "survived_count": int(np.count_nonzero(~escaped)),
            "escaped_count": int(np.count_nonzero(escaped)),
            "family_escape_count": int(sum(family_escape)),
            "later_escape_family_count": later_escape_families,
            "escape_steps": escape_steps,
        },
        "nonperiodicity": {
            "nonperiodic_count": int(np.count_nonzero(~np.asarray(near_periodic))),
            "near_periodic_count": int(np.count_nonzero(near_periodic)),
            "minimum_last_window_feature_rms": float(np.min(minimum_periodic_distances)),
        },
        "leading_tangent": {
            "checkpoints": cumulative_lle,
            "lost_positive_16384_to_32768_count": int(lost_positive),
        },
        "stationarity": stationarity,
        "basin_robustness": {
            "rows": robustness,
            "maximum_absolute_standardized_difference": maximum_robustness,
        },
        "recurrence": {
            "trajectory_positive_event_count": int(sum(row["events"] > 0 for row in recurrence)),
            "median_rate": float(np.median([row["rate"] for row in recurrence])),
            "minimum_rms": float(min(row["minimum_rms"] for row in recurrence if row["minimum_rms"] is not None)),
        },
        "perturbation_actual_rms": {
            "target_1e-7_min": float(actual_small.min()),
            "target_1e-7_max": float(actual_small.max()),
            "target_1e-3_min": float(actual_large.min()),
            "target_1e-3_max": float(actual_large.max()),
        },
        "raw": {"path": str(raw_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(raw_path)},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "peak_memory_bytes": peak_memory,
        },
        "scope": {
            "finite_horizon_steps_after_burn_in": STEPS,
            "independent_families": 16,
            "correlated_trajectories_per_family": 3,
            "not_proved": ["infinite-time attractor", "positive-measure basin", "SRB measure", "escape rate exactly zero"],
        },
        "gpu_field_state_step_updates": 48 * (BURN_IN + STEPS),
        "gpu_tangent_jvp_updates": 16 * STEPS,
        "model_forward": 0,
        "network": 0,
        "paid_cost_jpy": 0,
        "elapsed_seconds": time.time() - started,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {"run_id": RUN_ID, "classification": classification, "result_sha256": sha256(OUTPUT / "result.json")},
    )
    print(json.dumps({"run_id": RUN_ID, "classification": classification, "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
