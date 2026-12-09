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
from run_av3o_tangent_lle_confirmation import analytic_step_and_jvp


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3P-LEADING-LYAPUNOV-SPECTRUM-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3P_LEADING_LYAPUNOV_SPECTRUM_PREREG_20260905_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
TANGENT_SOURCE = Path(__file__).with_name("run_av3o_tangent_lle_confirmation.py")
O1_RESULT = ROOT / "runs" / "SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001" / "result.json"
CALIBRATION = ROOT / "runs" / "SL8B-AV3B-PCA-EKG-CALIBRATION-20260827-001" / "pca_ekg_calibration.npz"
PARAMETER_SOURCE = ROOT / "runs" / "SL8B-AV3A-FEASIBILITY-EXPLORE096-20260827-001" / "result.json"
SEEDS = list(range(327000, 327016))
ORACLE_SEEDS = [327900, 327901, 327902]
CONDITIONS = ["full", "attraction_only", "norm_matched_sham"]
TANGENT_COUNT = 8
STEPS = 4096
BURN_IN = 512
SAMPLE_EVERY = 8
CHECKPOINTS = [1024, 2048, 4096]
TINY = np.finfo(np.float64).tiny
O1_MEDIAN = 0.1097432164378514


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
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }


def initial_orthonormal_bases(seeds: list[int], count: int, device: torch.device) -> torch.Tensor:
    dimension = PARAMS.channels * PARAMS.size * PARAMS.size
    bases = []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed + 1_500_000))
        matrix = rng.normal(size=(dimension, count))
        q, _ = np.linalg.qr(matrix, mode="reduced")
        bases.append(q.T.reshape(count, PARAMS.channels, PARAMS.size, PARAMS.size))
    return torch.tensor(np.stack(bases), dtype=torch.float64, device=device)


def multi_step_and_jvp(
    model: DirectTorchSemanticLenia,
    state: torch.Tensor,
    basis: torch.Tensor,
    condition_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    batch, count, channels, height, width = basis.shape
    potential = model.potential(state)
    dpotential = model.potential(basis.reshape(batch * count, channels, height, width)).reshape(
        batch, count, channels, height, width
    )
    z = (potential - model.params.mu) / model.params.sigma
    exponential = torch.exp(-0.5 * z * z)
    signed = 2.0 * exponential - 1.0
    ds_du = -2.0 * exponential * (potential - model.params.mu) / (model.params.sigma**2)
    ds = ds_du[:, None, ...] * dpotential

    positive = torch.clamp_min(signed, 0.0)
    negative = torch.clamp_max(signed, 0.0)
    dpositive = torch.where(signed[:, None, ...] > 0.0, ds, torch.zeros_like(ds))
    dnegative = torch.where(signed[:, None, ...] < 0.0, ds, torch.zeros_like(ds))
    rms = torch.sqrt(torch.mean(negative * negative, dim=(-2, -1), keepdim=True))
    safe_rms = torch.clamp_min(rms, torch.finfo(state.dtype).tiny)
    dr = torch.mean(negative[:, None, ...] * dnegative, dim=(-2, -1), keepdim=True) / safe_rms[:, None, ...]
    dr = torch.where(rms[:, None, ...] > 0.0, dr, torch.zeros_like(dr))

    full_force = signed
    attraction_force = positive
    sham_force = positive - rms
    full_dforce = ds
    attraction_dforce = dpositive
    sham_dforce = dpositive - dr
    state_codes = condition_codes.view(-1, 1, 1, 1)
    tangent_codes = condition_codes.view(-1, 1, 1, 1, 1)
    force = torch.where(
        state_codes == 0, full_force, torch.where(state_codes == 1, attraction_force, sham_force)
    )
    dforce = torch.where(
        tangent_codes == 0,
        full_dforce,
        torch.where(tangent_codes == 1, attraction_dforce, sham_dforce),
    )
    preclip = state + model.params.dt * force
    dpreclip = basis + model.params.dt * dforce
    active = (preclip > 0.0) & (preclip < 1.0)
    next_state = torch.clamp(preclip, 0.0, 1.0)
    next_basis = torch.where(active[:, None, ...], dpreclip, torch.zeros_like(dpreclip))
    diagnostics = {
        "clip_kink_count": ((preclip == 0.0) | (preclip == 1.0)).sum(dim=(1, 2, 3)).to(torch.int64),
        "growth_kink_count": (signed == 0.0).sum(dim=(1, 2, 3)).to(torch.int64),
    }
    return next_state, next_basis, diagnostics


def qr_renormalize(basis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    batch, count, channels, height, width = basis.shape
    dimension = channels * height * width
    matrix = basis.reshape(batch, count, dimension).transpose(1, 2)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.abs(torch.diagonal(r, dim1=-2, dim2=-1))
    logs = torch.log(torch.clamp_min(diagonal, torch.finfo(basis.dtype).tiny))
    normalized = q.transpose(1, 2).reshape(batch, count, channels, height, width)
    identity = torch.eye(count, dtype=basis.dtype, device=basis.device)[None, ...]
    orthogonality_error = torch.max(torch.abs(q.transpose(1, 2) @ q - identity), dim=-1).values.max(dim=-1).values
    reconstruction = q @ r
    relative_rms_error = torch.sqrt(torch.mean((reconstruction - matrix) ** 2, dim=(1, 2))) / torch.clamp_min(
        torch.sqrt(torch.mean(matrix * matrix, dim=(1, 2))), torch.finfo(basis.dtype).tiny
    )
    return normalized, logs, {
        "orthogonality_error": orthogonality_error,
        "relative_reconstruction_rms_error": relative_rms_error,
        "zero_diagonal_count": (diagonal == 0.0).sum(dim=1).to(torch.int64),
    }


def run_oracle(device: torch.device) -> dict:
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    rng = np.random.Generator(np.random.PCG64(ORACLE_SEEDS[0]))
    state = torch.tensor(0.05 + 0.40 * rng.random((3, 3, 32, 32)), dtype=torch.float64, device=device)
    raw = torch.tensor(rng.normal(size=(3, 4, 3, 32, 32)), dtype=torch.float64, device=device)
    basis, _, initial_qr = qr_renormalize(raw)
    codes = torch.arange(3, dtype=torch.int64, device=device)
    vector_state, vector_jvp, _ = multi_step_and_jvp(model, state, basis, codes)
    loop_values = []
    loop_state = None
    for index in range(4):
        single_state, single_jvp, _ = analytic_step_and_jvp(model, state, basis[:, index], codes)
        loop_values.append(single_jvp)
        if loop_state is None:
            loop_state = single_state
    loop_jvp = torch.stack(loop_values, dim=1)
    renormalized, _, qr_diagnostics = qr_renormalize(vector_jvp)
    finite = bool(
        torch.all(torch.isfinite(vector_state))
        and torch.all(torch.isfinite(vector_jvp))
        and torch.all(torch.isfinite(renormalized))
    )
    maximum_jvp = float(torch.max(torch.abs(vector_jvp - loop_jvp)).cpu())
    maximum_state = float(torch.max(torch.abs(vector_state - loop_state)).cpu())
    orthogonality = float(qr_diagnostics["orthogonality_error"].max().cpu())
    reconstruction = float(qr_diagnostics["relative_reconstruction_rms_error"].max().cpu())
    initial_orthogonality = float(initial_qr["orthogonality_error"].max().cpu())
    gates = {
        "all_finite": finite,
        "vectorized_loop_jvp_max_le_1e_12": maximum_jvp <= 1e-12,
        "state_max_le_1e_14": maximum_state <= 1e-14,
        "qr_orthogonality_max_le_1e_12": orthogonality <= 1e-12,
        "qr_reconstruction_relative_rms_le_1e_12": reconstruction <= 1e-12,
        "initial_qr_orthogonality_max_le_1e_12": initial_orthogonality <= 1e-12,
    }
    return {
        "maximum_vectorized_loop_jvp_difference": maximum_jvp,
        "maximum_state_difference": maximum_state,
        "maximum_qr_orthogonality_error": orthogonality,
        "maximum_qr_reconstruction_relative_rms_error": reconstruction,
        "maximum_initial_qr_orthogonality_error": initial_orthogonality,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def run_trajectories(device: torch.device, calibration: dict[str, np.ndarray]) -> tuple[list[dict], dict, dict]:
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
        seed_bases = initial_orthonormal_bases(SEEDS, TANGENT_COUNT, device)
        basis = seed_bases[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1, -1).reshape(
            trajectories, TANGENT_COUNT, PARAMS.channels, PARAMS.size, PARAMS.size
        ).clone()
        condition_codes = torch.arange(len(CONDITIONS), dtype=torch.int64, device=device).repeat(len(SEEDS))
        initial_matrix = basis.reshape(trajectories, TANGENT_COUNT, -1)
        identity = torch.eye(TANGENT_COUNT, dtype=torch.float64, device=device)[None, ...]
        initial_error = float(torch.max(torch.abs(initial_matrix @ initial_matrix.transpose(1, 2) - identity)).cpu())

        samples = STEPS // SAMPLE_EVERY
        logs = torch.empty((STEPS, trajectories, TANGENT_COUNT), dtype=torch.float64, device=device)
        masses = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        features = torch.empty((samples, trajectories, 192), dtype=torch.float64, device=device)
        clip_kinks = torch.zeros(trajectories, dtype=torch.int64, device=device)
        growth_kinks = torch.zeros(trajectories, dtype=torch.int64, device=device)
        zero_diagonals = torch.zeros(trajectories, dtype=torch.int64, device=device)
        maximum_orthogonality = torch.zeros(trajectories, dtype=torch.float64, device=device)
        maximum_reconstruction = torch.zeros(trajectories, dtype=torch.float64, device=device)
        sample_index = 0

        for step_index in range(STEPS):
            primary, propagated, step_diagnostics = multi_step_and_jvp(model, primary, basis, condition_codes)
            basis, step_logs, qr_diagnostics = qr_renormalize(propagated)
            logs[step_index] = step_logs
            clip_kinks += step_diagnostics["clip_kink_count"]
            growth_kinks += step_diagnostics["growth_kink_count"]
            zero_diagonals += qr_diagnostics["zero_diagonal_count"]
            maximum_orthogonality = torch.maximum(maximum_orthogonality, qr_diagnostics["orthogonality_error"])
            maximum_reconstruction = torch.maximum(
                maximum_reconstruction, qr_diagnostics["relative_reconstruction_rms_error"]
            )
            masses[step_index] = primary.mean(dim=(1, 2, 3))
            if step_index % SAMPLE_EVERY == 0:
                features[sample_index] = block_features_batch(primary)
                sample_index += 1

    logs_np = logs.cpu().numpy()
    masses_np = masses.cpu().numpy()
    features_np = features.cpu().numpy()
    projections_np = np.einsum(
        "tbf,kf->tbk",
        features_np - calibration["mean"][None, None, :],
        calibration["basis"] / calibration["scale"][:, None],
        optimize=True,
    )
    clip_np = clip_kinks.cpu().numpy()
    growth_np = growth_kinks.cpu().numpy()
    zero_np = zero_diagonals.cpu().numpy()
    ortho_np = maximum_orthogonality.cpu().numpy()
    recon_np = maximum_reconstruction.cpu().numpy()
    records = []
    index = 0
    for seed in SEEDS:
        for condition in CONDITIONS:
            spectrum = np.mean(logs_np[:, index, :], axis=0)
            checkpoints = {
                str(point): np.mean(logs_np[:point, index, :], axis=0).tolist() for point in CHECKPOINTS
            }
            records.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "spectrum": spectrum.tolist(),
                    "checkpoint_spectrum": checkpoints,
                    "positive_leading_count": int(np.count_nonzero(spectrum > 0.002)),
                    "sum_first_8": float(np.sum(spectrum)),
                    "ordering_violation_count": int(np.count_nonzero(spectrum[:-1] < spectrum[1:])),
                    "finite": bool(np.all(np.isfinite(logs_np[:, index, :])) and np.all(np.isfinite(features_np[:, index]))),
                    "range_min": float(primary[index].min().cpu()),
                    "range_max": float(primary[index].max().cpu()),
                    "near_periodic": near_periodic(features_np[:, index]),
                    "recurrence": recurrence_metrics(
                        projections_np[:, index, :], float(calibration["recurrence_threshold"])
                    ),
                    "spectral_entropy": spectral_entropy(masses_np[:, index]),
                    "clip_kink_count": int(clip_np[index]),
                    "growth_kink_count": int(growth_np[index]),
                    "zero_qr_diagonal_count": int(zero_np[index]),
                    "maximum_qr_orthogonality_error": float(ortho_np[index]),
                    "maximum_qr_reconstruction_relative_rms_error": float(recon_np[index]),
                }
            )
            index += 1
    arrays = {
        "local_log_diagonal": logs_np.astype(np.float32),
        "mass": masses_np.astype(np.float32),
        "features": features_np.astype(np.float32),
        "pca_ekg": projections_np.astype(np.float32),
        "seed": np.repeat(np.asarray(SEEDS, dtype=np.int64), len(CONDITIONS)),
        "condition_code": np.tile(np.arange(len(CONDITIONS), dtype=np.int8), len(SEEDS)),
    }
    diagnostics = {
        "initial_orthogonality_error": initial_error,
        "maximum_qr_orthogonality_error": float(np.max(ortho_np)),
        "maximum_qr_reconstruction_relative_rms_error": float(np.max(recon_np)),
        "total_zero_qr_diagonals": int(np.sum(zero_np)),
        "total_clip_kinks": int(np.sum(clip_np)),
        "total_growth_kinks": int(np.sum(growth_np)),
    }
    return records, arrays, diagnostics


def summarize_condition(rows: list[dict], bootstrap_offset: int) -> dict:
    spectra = np.asarray([row["spectrum"] for row in rows], dtype=np.float64)
    rank_summaries = []
    for rank in range(TANGENT_COUNT):
        values = spectra[:, rank]
        rank_summaries.append(
            {
                "rank": rank + 1,
                "median": float(np.median(values)),
                "median_bootstrap_95ci": bootstrap_interval(
                    values, 340000 + bootstrap_offset * 100 + rank, statistic="median"
                ),
                "positive_n": int(np.count_nonzero(values > 0.002)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            }
        )
    checkpoint = {}
    for point in CHECKPOINTS:
        matrix = np.asarray([row["checkpoint_spectrum"][str(point)] for row in rows], dtype=np.float64)
        checkpoint[str(point)] = {
            "median_spectrum": np.median(matrix, axis=0).tolist(),
            "rank1_positive_n": int(np.count_nonzero(matrix[:, 0] > 0.002)),
            "rank2_positive_n": int(np.count_nonzero(matrix[:, 1] > 0.002)),
        }
    median_spectrum = np.median(spectra, axis=0)
    cumulative = np.cumsum(median_spectrum)
    ky = {"status": "not_identified_within_first_8", "lower_bound": None, "value": None}
    if np.all(cumulative > 0.0):
        ky = {"status": "lower_bound_only", "lower_bound": 8.0, "value": None}
    else:
        nonnegative = np.flatnonzero(cumulative >= 0.0)
        if nonnegative.size == 0:
            ky = {"status": "identified_within_first_8", "lower_bound": None, "value": 0.0}
        else:
            j = int(nonnegative[-1])
            if j + 1 < TANGENT_COUNT and median_spectrum[j + 1] < 0.0:
                value = (j + 1) + cumulative[j] / abs(median_spectrum[j + 1])
                ky = {"status": "identified_within_first_8", "lower_bound": None, "value": float(value)}
    return {
        "n": len(rows),
        "rank_summaries": rank_summaries,
        "median_spectrum": median_spectrum.tolist(),
        "checkpoint": checkpoint,
        "median_positive_leading_count": float(np.median([row["positive_leading_count"] for row in rows])),
        "minimum_positive_leading_count": int(min(row["positive_leading_count"] for row in rows)),
        "median_sum_first_8": float(np.median([row["sum_first_8"] for row in rows])),
        "near_periodic_n": int(sum(row["near_periodic"] for row in rows)),
        "recurrence_event_n": int(sum(row["recurrence"]["events"] > 0 for row in rows)),
        "median_recurrence_rate": float(np.median([row["recurrence"]["rate"] for row in rows])),
        "median_spectral_entropy": float(np.median([row["spectral_entropy"] for row in rows])),
        "total_ordering_violations": int(sum(row["ordering_violation_count"] for row in rows)),
        "kaplan_yorke": ky,
    }


def evaluate(records: list[dict]) -> dict:
    indexed = {
        condition: {row["seed"]: row for row in records if row["condition"] == condition} for condition in CONDITIONS
    }
    summaries = {
        condition: summarize_condition([indexed[condition][seed] for seed in SEEDS], CONDITIONS.index(condition))
        for condition in CONDITIONS
    }
    full = summaries["full"]
    rank1 = full["rank_summaries"][0]
    rank2 = full["rank_summaries"][1]
    leading_gates = {
        "rank1_positive_at_least_14": rank1["positive_n"] >= 14,
        "rank1_median_gt_0_01": rank1["median"] > 0.01,
        "rank1_ci_lower_gt_0_002": rank1["median_bootstrap_95ci"][0] > 0.002,
        "checkpoint_1024_rank1_positive_at_least_14": full["checkpoint"]["1024"]["rank1_positive_n"] >= 14,
        "checkpoint_2048_rank1_positive_at_least_14": full["checkpoint"]["2048"]["rank1_positive_n"] >= 14,
        "checkpoint_4096_rank1_positive_at_least_14": full["checkpoint"]["4096"]["rank1_positive_n"] >= 14,
        "o1_median_absolute_difference_le_0_02": abs(rank1["median"] - O1_MEDIAN) <= 0.02,
        "near_periodic_at_most_2": full["near_periodic_n"] <= 2,
        "recurrence_event_at_least_14": full["recurrence_event_n"] >= 14,
    }
    hyperchaos_gates = {
        "rank2_positive_at_least_14": rank2["positive_n"] >= 14,
        "rank2_median_gt_0_01": rank2["median"] > 0.01,
        "rank2_ci_lower_gt_0_002": rank2["median_bootstrap_95ci"][0] > 0.002,
        "checkpoint_1024_rank2_positive_at_least_14": full["checkpoint"]["1024"]["rank2_positive_n"] >= 14,
        "checkpoint_2048_rank2_positive_at_least_14": full["checkpoint"]["2048"]["rank2_positive_n"] >= 14,
        "checkpoint_4096_rank2_positive_at_least_14": full["checkpoint"]["4096"]["rank2_positive_n"] >= 14,
    }
    confirmed_positive = 0
    for summary in full["rank_summaries"]:
        if summary["positive_n"] >= 14 and summary["median_bootstrap_95ci"][0] > 0.002:
            confirmed_positive += 1
        else:
            break
    contrasts = {}
    for comparator_index, comparator in enumerate(("attraction_only", "norm_matched_sham")):
        differences = np.asarray(
            [indexed["full"][seed]["spectrum"][0] - indexed[comparator][seed]["spectrum"][0] for seed in SEEDS],
            dtype=np.float64,
        )
        contrasts[comparator] = {
            "mean_rank1_difference": float(np.mean(differences)),
            "bootstrap_95ci": bootstrap_interval(differences, 342000 + comparator_index, statistic="mean"),
        }
    attraction = summaries["attraction_only"]
    sham = summaries["norm_matched_sham"]
    attraction_rank1 = attraction["rank_summaries"][0]
    sham_rank1 = sham["rank_summaries"][0]
    repulsion_gates = {
        "attraction_rank1_positive_at_most_2": attraction_rank1["positive_n"] <= 2,
        "attraction_rank1_ci_upper_le_0_002": attraction_rank1["median_bootstrap_95ci"][1] <= 0.002,
        "attraction_near_periodic_at_least_14": attraction["near_periodic_n"] >= 14,
        "sham_rank1_positive_at_most_2": sham_rank1["positive_n"] <= 2,
        "sham_rank1_ci_upper_le_0_002": sham_rank1["median_bootstrap_95ci"][1] <= 0.002,
        "sham_near_periodic_at_least_14": sham["near_periodic_n"] >= 14,
        "full_minus_attraction_mean_ge_0_05": contrasts["attraction_only"]["mean_rank1_difference"] >= 0.05,
        "full_minus_attraction_ci_lower_gt_0_02": contrasts["attraction_only"]["bootstrap_95ci"][0] > 0.02,
        "full_minus_sham_mean_ge_0_05": contrasts["norm_matched_sham"]["mean_rank1_difference"] >= 0.05,
        "full_minus_sham_ci_lower_gt_0_02": contrasts["norm_matched_sham"]["bootstrap_95ci"][0] > 0.02,
    }
    return {
        "summaries": summaries,
        "rank1_contrasts": contrasts,
        "leading_spectrum_gates": leading_gates,
        "leading_spectrum_supported": bool(all(leading_gates.values())),
        "repulsion_necessity_gates": repulsion_gates,
        "repulsion_necessity_supported": bool(all(repulsion_gates.values())),
        "hyperchaos_gates": hyperchaos_gates,
        "operational_hyperchaos_supported": bool(all(hyperchaos_gates.values())),
        "confirmed_positive_leading_exponents": confirmed_positive,
        "positive_exponent_count_at_least_8": confirmed_positive == TANGENT_COUNT,
    }


def main() -> None:
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    device = torch.device("cuda:0")
    oracle = run_oracle(device)
    if not oracle["passed"]:
        raise RuntimeError(f"spectrum oracle failed: {oracle['gates']}")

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
        "tangent_source_sha256": sha256(TANGENT_SOURCE),
        "o1_result_sha256": sha256(O1_RESULT),
        "calibration_sha256": sha256(CALIBRATION),
        "parameter_source_sha256": sha256(PARAMETER_SOURCE),
        "params": PARAMS.to_dict(),
        "seeds": SEEDS,
        "oracle_seeds": ORACLE_SEEDS,
        "conditions": CONDITIONS,
        "dtype": "fp64",
        "steps": STEPS,
        "burn_in": BURN_IN,
        "sample_every": SAMPLE_EVERY,
        "tangent_count": TANGENT_COUNT,
        "qr_interval": 1,
        "checkpoints": CHECKPOINTS,
        "expected_state_trajectories": 48,
        "expected_tangent_trajectories": 384,
        "network": 0,
        "download": 0,
        "package_change": 0,
        "model_forward": 0,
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
    part = parts / "fp64_leading8_spectrum.npz"
    np.savez_compressed(part, **arrays)
    evaluation = evaluate(records)
    technical_gates = {
        "oracle_passed": oracle["passed"],
        "state_trajectory_count_exact_48": len(records) == 48,
        "tangent_trajectory_count_exact_384": len(records) * TANGENT_COUNT == 384,
        "all_finite": all(row["finite"] for row in records),
        "all_ranges_valid": all(row["range_min"] >= 0.0 and row["range_max"] <= 1.0 for row in records),
        "initial_orthogonality_error_le_1e_12": diagnostics["initial_orthogonality_error"] <= 1e-12,
        "qr_orthogonality_error_le_1e_12": diagnostics["maximum_qr_orthogonality_error"] <= 1e-12,
        "qr_reconstruction_relative_rms_le_1e_12": diagnostics["maximum_qr_reconstruction_relative_rms_error"] <= 1e-12,
        "peak_memory_at_most_8_gib": peak <= 8 * 1024**3,
        "network_zero": True,
        "model_forward_zero": True,
        "paid_cost_zero": True,
    }
    technical_complete = bool(all(technical_gates.values()))
    supported = bool(
        technical_complete
        and evaluation["leading_spectrum_supported"]
        and evaluation["repulsion_necessity_supported"]
    )
    result = {
        "run_id": RUN_ID,
        "technical_complete": technical_complete,
        "technical_gates": technical_gates,
        "technical_oracle": oracle,
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": peak,
        "state_trajectory_count": len(records),
        "tangent_trajectory_count": len(records) * TANGENT_COUNT,
        "diagnostics": diagnostics,
        "evaluation": evaluation,
        "records": records,
        "part_sha256": sha256(part),
        "leading_spectrum_repulsion_confirmation_supported": supported,
        "operational_hyperchaos_supported": bool(
            technical_complete and evaluation["operational_hyperchaos_supported"]
        ),
    }
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {
            "run_id": RUN_ID,
            "status": "complete",
            "leading_spectrum_repulsion_confirmation_supported": supported,
            "operational_hyperchaos_supported": result["operational_hyperchaos_supported"],
        },
    )
    print(
        json.dumps(
            {
                "run_id": RUN_ID,
                "supported": supported,
                "operational_hyperchaos_supported": result["operational_hyperchaos_supported"],
                "confirmed_positive_leading_exponents": evaluation["confirmed_positive_leading_exponents"],
                "elapsed_seconds": elapsed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
