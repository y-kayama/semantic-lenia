from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import (
    BURN_IN,
    PARAMS,
    SEEDS,
    STEPS,
    DirectTorchSemanticLenia,
    block_features_batch,
    initial_states,
    near_periodic,
    perturbation_directions,
    torch_environment,
)


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3N2-EPSILON-SCALE-DIAGNOSTIC-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3N2_EPSILON_SCALE_DIAGNOSTIC_PLAN_20260905_JA.md"
UPSTREAM_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
UPSTREAM_RESULT = ROOT / "runs" / "SL8B-AV3N1-TORCH-DIRECT-PRECISION-REPLICATION-20260905-001" / "result.json"
EPSILONS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
CONDITIONS = ["full", "attraction_only"]
DTYPES = {"fp64": torch.float64, "fp32": torch.float32}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_panel(base: torch.Tensor, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, list[dict]]:
    directions_by_seed = perturbation_directions(SEEDS, dtype, device)
    primaries = []
    partners = []
    codes = []
    nominal = []
    labels = []
    for seed_index, seed in enumerate(SEEDS):
        for condition_code, condition in enumerate(CONDITIONS):
            for epsilon in EPSILONS:
                primary = base[seed_index]
                partner = torch.clamp(primary + epsilon * directions_by_seed[seed_index], 0.0, 1.0)
                primaries.append(primary)
                partners.append(partner)
                codes.append(condition_code)
                nominal.append(epsilon)
                labels.append({"seed": seed, "condition": condition, "epsilon": epsilon})
    return (
        torch.stack(primaries),
        torch.stack(partners),
        torch.tensor(codes, dtype=torch.int64, device=device),
        np.asarray(nominal, dtype=np.float64),
        labels,
    )


def run_dtype(dtype_name: str, dtype: torch.dtype, device: torch.device) -> tuple[list[dict], dict[str, np.ndarray]]:
    model = DirectTorchSemanticLenia(PARAMS, dtype, device)
    base = initial_states(model, SEEDS)
    full_codes = torch.zeros(len(SEEDS), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN):
            base = model.step(base, full_codes)
        primary, partner, codes, nominal, labels = build_panel(base, dtype, device)
        realized = torch.sqrt(torch.mean((partner - primary) ** 2, dim=(1, 2, 3))).detach().cpu().numpy().astype(np.float64)
        trajectories = primary.shape[0]
        nominal_t = torch.tensor(nominal, dtype=dtype, device=device)
        floor_logs = torch.tensor(np.log(1e-300 / nominal), dtype=torch.float64, device=device)
        logs = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        zero_distance = torch.empty((STEPS, trajectories), dtype=torch.bool, device=device)
        masses = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        features = torch.empty((STEPS // 4, trajectories, 192), dtype=dtype, device=device)
        sample_index = 0

        for step_index in range(STEPS):
            combined = torch.cat([primary, partner], dim=0)
            combined_codes = torch.cat([codes, codes], dim=0)
            next_combined = model.step(combined, combined_codes)
            primary_next, partner_next = next_combined.chunk(2, dim=0)
            difference = partner_next - primary_next
            distance = torch.sqrt(torch.mean(difference * difference, dim=(1, 2, 3)))
            valid = torch.isfinite(distance) & (distance > 0)
            step_logs = floor_logs.clone()
            step_logs[valid] = torch.log(distance[valid].to(torch.float64) / nominal_t[valid].to(torch.float64))
            logs[step_index] = step_logs
            zero_distance[step_index] = ~valid
            scale = torch.ones_like(distance)
            scale[valid] = nominal_t[valid] / distance[valid]
            renormalized = torch.clamp(primary_next + difference * scale[:, None, None, None], 0.0, 1.0)
            partner = torch.where(valid[:, None, None, None], renormalized, primary_next)
            primary = primary_next
            masses[step_index] = primary.mean(dim=(1, 2, 3)).to(torch.float64)
            if step_index % 4 == 0:
                features[sample_index] = block_features_batch(primary)
                sample_index += 1

    logs_np = logs.detach().cpu().numpy()
    zero_np = zero_distance.detach().cpu().numpy()
    masses_np = masses.detach().cpu().numpy()
    features_np = features.detach().cpu().numpy().astype(np.float64)
    records = []
    half = STEPS // 2
    for index, label in enumerate(labels):
        trajectory_logs = logs_np[:, index]
        rounded, counts = np.unique(np.round(trajectory_logs, decimals=10), return_counts=True)
        records.append(
            {
                "dtype": dtype_name,
                **label,
                "realized_perturbation_rms": float(realized[index]),
                "realized_to_nominal_ratio": float(realized[index] / nominal[index]),
                "lyapunov_per_step": float(np.mean(trajectory_logs)),
                "lyapunov_first_half": float(np.mean(trajectory_logs[:half])),
                "lyapunov_second_half": float(np.mean(trajectory_logs[half:])),
                "positive_lle": bool(np.mean(trajectory_logs) > 0.002),
                "zero_distance_fraction": float(np.mean(zero_np[:, index])),
                "step_log_unique_count_rounded_1e_10": int(rounded.size),
                "step_log_modal_fraction_rounded_1e_10": float(counts.max() / counts.sum()),
                "step_log_median": float(np.median(trajectory_logs)),
                "step_log_q05": float(np.quantile(trajectory_logs, 0.05)),
                "step_log_q95": float(np.quantile(trajectory_logs, 0.95)),
                "near_periodic": near_periodic(features_np[:, index, :]),
                "final_mean_activity": float(masses_np[-1, index]),
                "finite": bool(np.all(np.isfinite(trajectory_logs)) and np.all(np.isfinite(features_np[:, index, :]))),
            }
        )
    arrays = {
        "log_growth": logs_np.astype(np.float32),
        "zero_distance": zero_np.astype(np.uint8),
        "mass": masses_np.astype(np.float32),
        "features": features_np.astype(np.float32),
        "seed": np.asarray([row["seed"] for row in labels], dtype=np.int64),
        "condition_code": np.asarray([CONDITIONS.index(row["condition"]) for row in labels], dtype=np.int8),
        "epsilon": np.asarray([row["epsilon"] for row in labels], dtype=np.float64),
    }
    return records, arrays


def summarize(records: list[dict]) -> dict:
    output = {}
    for dtype_name in DTYPES:
        output[dtype_name] = {}
        for condition in CONDITIONS:
            output[dtype_name][condition] = {}
            for epsilon in EPSILONS:
                rows = [
                    row
                    for row in records
                    if row["dtype"] == dtype_name and row["condition"] == condition and row["epsilon"] == epsilon
                ]
                lle = np.asarray([row["lyapunov_per_step"] for row in rows])
                output[dtype_name][condition][f"{epsilon:.0e}"] = {
                    "n": len(rows),
                    "median_lle": float(np.median(lle)),
                    "positive_lle_n": int(sum(row["positive_lle"] for row in rows)),
                    "near_periodic_n": int(sum(row["near_periodic"] for row in rows)),
                    "median_realized_to_nominal_ratio": float(np.median([row["realized_to_nominal_ratio"] for row in rows])),
                    "median_zero_distance_fraction": float(np.median([row["zero_distance_fraction"] for row in rows])),
                    "median_step_log_modal_fraction": float(np.median([row["step_log_modal_fraction_rounded_1e_10"] for row in rows])),
                }
    return output


def interpret(summary: dict) -> dict:
    attraction = summary["fp32"]["attraction_only"]
    larger = [attraction[key] for key in ("1e-06", "3e-06", "1e-05")]
    artifact = bool(
        all(row["median_lle"] < 0.002 and row["positive_lle_n"] <= 2 for row in larger)
        and attraction["1e-07"]["median_lle"] - attraction["1e-06"]["median_lle"] >= 0.01
    )
    robust = bool(all(row["median_lle"] > 0.01 and row["positive_lle_n"] >= 14 for row in larger))
    full_control = bool(
        all(
            summary[dtype_name]["full"][f"{epsilon:.0e}"]["median_lle"] > 0.01
            and summary[dtype_name]["full"][f"{epsilon:.0e}"]["positive_lle_n"] >= 14
            for dtype_name in DTYPES
            for epsilon in EPSILONS
        )
    )
    classification = "quantization_scale_artifact_supported" if artifact else "scale_robust_transverse_instability_supported" if robust else "inconclusive"
    return {
        "classification": classification,
        "quantization_scale_artifact_supported": artifact,
        "scale_robust_transverse_instability_supported": robust,
        "full_positive_control_all_dtype_epsilon": full_control,
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    OUTPUT.mkdir(parents=True)
    parts = OUTPUT / "parts"
    parts.mkdir()
    source = Path(__file__).resolve()
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "post_hoc_exploratory_mechanism_diagnostic",
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(source),
        "upstream_source_sha256": sha256(UPSTREAM_SOURCE),
        "upstream_result_sha256": sha256(UPSTREAM_RESULT),
        "seeds": SEEDS,
        "dtypes": list(DTYPES),
        "conditions": CONDITIONS,
        "epsilons": EPSILONS,
        "burn_in": BURN_IN,
        "steps": STEPS,
        "expected_pair_count": 320,
        "model_forward": 0,
        "network": 0,
        "download": 0,
        "package_change": 0,
        "paid_cost_jpy": 0,
        "environment": torch_environment(),
    }
    write_json(OUTPUT / "run_lock.json", lock)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    records = []
    part_hashes = {}
    for dtype_name, dtype in DTYPES.items():
        dtype_records, arrays = run_dtype(dtype_name, dtype, device)
        part = parts / f"{dtype_name}_epsilon_panel.npz"
        np.savez_compressed(part, **arrays)
        part_hashes[dtype_name] = sha256(part)
        records.extend(dtype_records)
    summary = summarize(records)
    interpretation = interpret(summary)
    result = {
        "run_id": RUN_ID,
        "classification": "post_hoc_exploratory_mechanism_diagnostic",
        "technical_complete": bool(len(records) == 320 and all(row["finite"] for row in records)),
        "pair_count": len(records),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "summary": summary,
        "interpretation": interpretation,
        "part_sha256": part_hashes,
        "records": records,
        "does_not_rescue_or_reclassify_v3n1": True,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(OUTPUT / "complete.json", {"run_id": RUN_ID, "status": "complete", "interpretation": interpretation})
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
