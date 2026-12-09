from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3N1-TORCH-DIRECT-PRECISION-REPLICATION-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3N_TORCH_DIRECT_PRECISION_REPLICATION_PREREG_20260905_JA.md"
CALIBRATION = ROOT / "runs" / "SL8B-AV3B-PCA-EKG-CALIBRATION-20260827-001" / "pca_ekg_calibration.npz"
ORACLE_CORE = Path(__file__).with_name("semantic_lenia_autonomous.py")
PARAMETER_SOURCE = ROOT / "runs" / "SL8B-AV3A-FEASIBILITY-EXPLORE096-20260827-001" / "result.json"
SEEDS = list(range(324000, 324016))
ORACLE_SEEDS = [324900, 324901, 324902, 324903]
CONDITIONS = ["full", "attraction_only", "norm_matched_sham"]
DTYPES = {"fp64": torch.float64, "fp32": torch.float32}
PERTURBATION_RMS = 1e-7
STEPS = 2048
BURN_IN = 512
SAMPLE_EVERY = 4


@dataclass(frozen=True)
class Params:
    size: int = 32
    channels: int = 3
    mu: float = 0.17300517615672792
    sigma: float = 0.027859182573977948
    dt: float = 0.15238478440152015
    radius: int = 4
    ring_center: float = 0.3331881482226106
    ring_width: float = 0.147370416496886
    beta: float = 0.27782248418263406

    def to_dict(self) -> dict:
        return dict(self.__dict__)


PARAMS = Params()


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


class DirectTorchSemanticLenia:
    """Independent direct periodic-convolution implementation; no FFT is used."""

    def __init__(self, params: Params, dtype: torch.dtype, device: torch.device):
        self.params = params
        self.dtype = dtype
        self.device = device
        raw_weights: list[tuple[int, int, float]] = []
        for dy in range(-params.radius, params.radius + 1):
            for dx in range(-params.radius, params.radius + 1):
                rr = float(np.sqrt(dx * dx + dy * dy))
                if rr > params.radius:
                    continue
                scaled = rr / float(params.radius)
                weight = float(np.exp(-0.5 * ((scaled - params.ring_center) / params.ring_width) ** 2))
                raw_weights.append((dy, dx, weight))
        total = sum(weight for _, _, weight in raw_weights)
        self.shifts = [(dy, dx, weight / total) for dy, dx, weight in raw_weights]
        semantic_role = torch.tensor(
            [[0.70, 0.20, 0.10], [0.20, 0.65, 0.15], [0.10, 0.15, 0.75]],
            dtype=dtype,
            device=device,
        )
        eye = torch.eye(params.channels, dtype=dtype, device=device)
        self.coupling = (1.0 - params.beta) * eye + params.beta * semantic_role

    def kernel_sum(self) -> float:
        weights = torch.tensor([weight for _, _, weight in self.shifts], dtype=self.dtype, device=self.device)
        return float(weights.sum().detach().cpu())

    def convolve(self, state: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(state)
        for dy, dx, weight in self.shifts:
            result.add_(torch.roll(state, shifts=(dy, dx), dims=(-2, -1)), alpha=weight)
        return result

    def potential(self, state: torch.Tensor) -> torch.Tensor:
        convolved = self.convolve(state)
        return torch.einsum("cd,bdxy->bcxy", self.coupling, convolved)

    def step(self, state: torch.Tensor, condition_codes: torch.Tensor) -> torch.Tensor:
        potential = self.potential(state)
        z = (potential - self.params.mu) / self.params.sigma
        signed = 2.0 * torch.exp(-0.5 * z * z) - 1.0
        positive = torch.clamp_min(signed, 0.0)
        negative = torch.clamp_max(signed, 0.0)
        rms = torch.sqrt(torch.mean(negative * negative, dim=(-2, -1), keepdim=True))
        full_force = positive + negative
        attraction_force = positive
        sham_force = positive - rms
        codes = condition_codes.view(-1, 1, 1, 1)
        force = torch.where(codes == 0, full_force, torch.where(codes == 1, attraction_force, sham_force))
        return torch.clamp(state + self.params.dt * force, 0.0, 1.0)


def load_calibration() -> dict[str, np.ndarray]:
    with np.load(CALIBRATION) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def initial_states(model: DirectTorchSemanticLenia, seeds: list[int]) -> torch.Tensor:
    raw = np.stack(
        [np.random.Generator(np.random.PCG64(seed)).random((PARAMS.channels, PARAMS.size, PARAMS.size)) for seed in seeds],
        axis=0,
    )
    state = torch.tensor(raw, dtype=model.dtype, device=model.device)
    smooth = model.convolve(state)
    lo = smooth.amin(dim=(-2, -1), keepdim=True)
    hi = smooth.amax(dim=(-2, -1), keepdim=True)
    return 0.05 + 0.40 * (smooth - lo) / torch.clamp_min(hi - lo, 1e-15)


def perturbation_directions(seeds: list[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    directions = []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed + 900_000))
        direction = rng.normal(size=(PARAMS.channels, PARAMS.size, PARAMS.size))
        direction /= np.sqrt(np.mean(direction * direction))
        directions.append(direction)
    return torch.tensor(np.stack(directions), dtype=dtype, device=device)


def block_features_batch(state: torch.Tensor, block: int = 4) -> torch.Tensor:
    batch, channels, height, width = state.shape
    return state.reshape(batch, channels, height // block, block, width // block, block).mean(dim=(3, 5)).reshape(batch, -1)


def spectral_entropy(values: np.ndarray) -> float:
    centered = np.asarray(values, dtype=np.float64) - float(np.mean(values))
    power = np.abs(np.fft.rfft(centered)) ** 2
    if power.size <= 2 or float(power[1:].sum()) <= 0.0:
        return 0.0
    distribution = power[1:] / power[1:].sum()
    return float(-(distribution * np.log(distribution + 1e-300)).sum() / np.log(distribution.size))


def recurrence_metrics(projections: np.ndarray, threshold: float, theiler: int = 16) -> dict:
    events = 0
    comparisons = 0
    minimum = np.inf
    for index in range(projections.shape[0]):
        if index + theiler + 1 >= projections.shape[0]:
            continue
        delta = projections[index + theiler + 1 :] - projections[index]
        distances = np.sqrt(np.sum(delta * delta, axis=1))
        events += int(np.count_nonzero(distances < threshold))
        comparisons += int(distances.size)
        minimum = min(minimum, float(distances.min()))
    return {
        "events": events,
        "comparisons": comparisons,
        "rate": float(events / comparisons) if comparisons else 0.0,
        "minimum": float(minimum) if np.isfinite(minimum) else None,
    }


def near_periodic(features: np.ndarray) -> bool:
    for lag in range(1, min(128, features.shape[0] - 1) + 1):
        rms = np.sqrt(np.mean((features[lag:] - features[:-lag]) ** 2, axis=1))
        if np.any(rms < 1e-10):
            return True
    return False


def bootstrap_interval(values: np.ndarray, seed: int, repetitions: int = 10_000, statistic: str = "mean") -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = values[rng.integers(0, values.size, size=(repetitions, values.size))]
    estimates = np.mean(samples, axis=1) if statistic == "mean" else np.median(samples, axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def run_oracle(device: torch.device) -> dict:
    import sys

    source_directory = str(Path(__file__).resolve().parent)
    if source_directory not in sys.path:
        sys.path.insert(0, source_directory)
    from semantic_lenia_autonomous import AV3Params, AutonomousSemanticLenia

    numpy_params = AV3Params(**PARAMS.to_dict())
    numpy_model = AutonomousSemanticLenia(numpy_params)
    comparisons = []
    for dtype_name, dtype in DTYPES.items():
        direct = DirectTorchSemanticLenia(PARAMS, dtype=dtype, device=device)
        for oracle_seed in ORACLE_SEEDS:
            rng = np.random.Generator(np.random.PCG64(oracle_seed))
            state_np = rng.random((PARAMS.channels, PARAMS.size, PARAMS.size), dtype=np.float64)
            state_torch = torch.tensor(state_np[None, ...], dtype=dtype, device=device)
            for code, condition in enumerate(CONDITIONS):
                torch_next = direct.step(state_torch, torch.tensor([code], dtype=torch.int64, device=device))[0]
                numpy_next = numpy_model.step(state_np, condition)
                maximum = float(np.max(np.abs(torch_next.detach().cpu().numpy().astype(np.float64) - numpy_next)))
                comparisons.append(
                    {"dtype": dtype_name, "oracle_seed": oracle_seed, "condition": condition, "maximum_abs_difference": maximum}
                )
    fp64_max = max(row["maximum_abs_difference"] for row in comparisons if row["dtype"] == "fp64")
    fp32_max = max(row["maximum_abs_difference"] for row in comparisons if row["dtype"] == "fp32")
    fp64_kernel_error = abs(DirectTorchSemanticLenia(PARAMS, torch.float64, device).kernel_sum() - 1.0)
    fp32_kernel_error = abs(DirectTorchSemanticLenia(PARAMS, torch.float32, device).kernel_sum() - 1.0)
    gates = {
        "twelve_fp64_comparisons": sum(row["dtype"] == "fp64" for row in comparisons) == 12,
        "twelve_fp32_comparisons": sum(row["dtype"] == "fp32" for row in comparisons) == 12,
        "fp64_max_le_1e_12": fp64_max <= 1e-12,
        "fp32_max_le_2e_6": fp32_max <= 2e-6,
        "fp64_kernel_error_le_1e_12": fp64_kernel_error <= 1e-12,
        "fp32_kernel_error_le_2e_6": fp32_kernel_error <= 2e-6,
    }
    return {
        "comparisons": comparisons,
        "fp64_maximum_abs_difference": fp64_max,
        "fp32_maximum_abs_difference": fp32_max,
        "fp64_kernel_sum_abs_error": fp64_kernel_error,
        "fp32_kernel_sum_abs_error": fp32_kernel_error,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def run_precision(dtype_name: str, dtype: torch.dtype, device: torch.device, calibration: dict) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    model = DirectTorchSemanticLenia(PARAMS, dtype=dtype, device=device)
    state = initial_states(model, SEEDS)
    full_codes = torch.zeros(len(SEEDS), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN):
            state = model.step(state, full_codes)

        primary = state[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape(-1, PARAMS.channels, PARAMS.size, PARAMS.size).clone()
        condition_codes = torch.arange(len(CONDITIONS), dtype=torch.int64, device=device).repeat(len(SEEDS))
        base_directions = perturbation_directions(SEEDS, dtype=dtype, device=device)
        directions = base_directions[:, None, ...].expand(-1, len(CONDITIONS), -1, -1, -1).reshape_as(primary).clone()
        partner = torch.clamp(primary + PERTURBATION_RMS * directions, 0.0, 1.0)
        realized = torch.sqrt(torch.mean((partner - primary) ** 2, dim=(1, 2, 3))).detach().cpu().numpy().astype(np.float64)

        trajectories = primary.shape[0]
        samples = STEPS // SAMPLE_EVERY
        log_growth = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        masses = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        spatial_variances = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        boundary_fractions = torch.empty((STEPS, trajectories), dtype=torch.float64, device=device)
        features = torch.empty((samples, trajectories, 192), dtype=dtype, device=device)
        sample_index = 0
        floor_log = float(np.log(1e-300 / PERTURBATION_RMS))

        for step_index in range(STEPS):
            combined = torch.cat([primary, partner], dim=0)
            combined_codes = torch.cat([condition_codes, condition_codes], dim=0)
            next_combined = model.step(combined, combined_codes)
            primary_next, partner_next = next_combined.chunk(2, dim=0)
            difference = partner_next - primary_next
            distance = torch.sqrt(torch.mean(difference * difference, dim=(1, 2, 3)))
            valid = torch.isfinite(distance) & (distance > 0)
            step_logs = torch.full((trajectories,), floor_log, dtype=torch.float64, device=device)
            step_logs[valid] = torch.log(distance[valid].to(torch.float64) / PERTURBATION_RMS)
            log_growth[step_index] = step_logs
            scale = torch.ones_like(distance)
            scale[valid] = PERTURBATION_RMS / distance[valid]
            renormalized = torch.clamp(primary_next + difference * scale[:, None, None, None], 0.0, 1.0)
            partner_next = torch.where(valid[:, None, None, None], renormalized, primary_next)
            primary, partner = primary_next, partner_next

            masses[step_index] = primary.mean(dim=(1, 2, 3)).to(torch.float64)
            channel_variance = torch.var(primary, dim=(-2, -1), correction=0)
            spatial_variances[step_index] = channel_variance.mean(dim=1).to(torch.float64)
            boundary_fractions[step_index] = ((primary < 1e-8) | (primary > 1.0 - 1e-8)).to(torch.float64).mean(dim=(1, 2, 3))
            if step_index % SAMPLE_EVERY == 0:
                features[sample_index] = block_features_batch(primary)
                sample_index += 1

    logs_np = log_growth.detach().cpu().numpy()
    masses_np = masses.detach().cpu().numpy()
    variance_np = spatial_variances.detach().cpu().numpy()
    boundary_np = boundary_fractions.detach().cpu().numpy()
    features_np = features.detach().cpu().numpy().astype(np.float64)
    projections_np = np.einsum(
        "tbf,kf->tbk",
        (features_np - calibration["mean"][None, None, :]) / 1.0,
        calibration["basis"] / calibration["scale"][:, None],
        optimize=True,
    )

    records = []
    half = STEPS // 2
    record_index = 0
    for seed in SEEDS:
        for condition in CONDITIONS:
            trajectory_features = features_np[:, record_index, :]
            projection = projections_np[:, record_index, :]
            recurrence = recurrence_metrics(projection, float(calibration["recurrence_threshold"]))
            records.append(
                {
                    "dtype": dtype_name,
                    "seed": seed,
                    "condition": condition,
                    "finite": bool(np.all(np.isfinite(trajectory_features)) and np.all(np.isfinite(logs_np[:, record_index]))),
                    "range_min": float(primary[record_index].min().detach().cpu()),
                    "range_max": float(primary[record_index].max().detach().cpu()),
                    "mean_activity": float(np.mean(masses_np[:, record_index])),
                    "mean_spatial_variance": float(np.mean(variance_np[:, record_index])),
                    "mean_boundary_fraction": float(np.mean(boundary_np[:, record_index])),
                    "initial_perturbation_realized_rms": float(realized[record_index]),
                    "lyapunov_per_step": float(np.mean(logs_np[:, record_index])),
                    "lyapunov_first_half": float(np.mean(logs_np[:half, record_index])),
                    "lyapunov_second_half": float(np.mean(logs_np[half:, record_index])),
                    "spectral_entropy": spectral_entropy(masses_np[:, record_index]),
                    "near_periodic": near_periodic(trajectory_features),
                    "recurrence": recurrence,
                }
            )
            record_index += 1

    arrays = {
        "log_growth": logs_np.astype(np.float32),
        "mass": masses_np.astype(np.float32),
        "pca_ekg": projections_np.astype(np.float32),
        "features": features_np.astype(np.float32),
        "seed": np.repeat(np.asarray(SEEDS, dtype=np.int64), len(CONDITIONS)),
        "condition_code": np.tile(np.arange(len(CONDITIONS), dtype=np.int8), len(SEEDS)),
    }
    perturbation_gate = bool(np.all((realized >= 0.75e-7) & (realized <= 1.25e-7)))
    return records, arrays, {
        "minimum_realized_perturbation_rms": float(realized.min()),
        "maximum_realized_perturbation_rms": float(realized.max()),
        "all_realized_perturbations_in_range": perturbation_gate,
    }


def summarize(records: list[dict], bootstrap_seed: int) -> dict:
    lle = np.asarray([row["lyapunov_per_step"] for row in records], dtype=np.float64)
    technical = [
        row["finite"]
        and row["range_min"] >= 0.0
        and row["range_max"] <= 1.0
        and 0.02 <= row["mean_activity"] <= 0.98
        and row["mean_spatial_variance"] >= 1e-5
        and row["mean_boundary_fraction"] < 0.98
        for row in records
    ]
    return {
        "n": len(records),
        "technical_n": int(sum(technical)),
        "positive_lle_n": int(np.count_nonzero(lle > 0.002)),
        "median_lle": float(np.median(lle)),
        "median_lle_bootstrap_95ci": bootstrap_interval(lle, bootstrap_seed, statistic="median"),
        "median_half_difference": float(np.median([abs(row["lyapunov_first_half"] - row["lyapunov_second_half"]) for row in records])),
        "near_periodic_n": int(sum(row["near_periodic"] for row in records)),
        "median_spectral_entropy": float(np.median([row["spectral_entropy"] for row in records])),
        "recurrence_event_n": int(sum(row["recurrence"]["events"] > 0 for row in records)),
        "median_recurrence_rate": float(np.median([row["recurrence"]["rate"] for row in records])),
    }


def evaluate_precision(dtype_name: str, records: list[dict]) -> dict:
    indexed = {
        condition: {row["seed"]: row for row in records if row["condition"] == condition}
        for condition in CONDITIONS
    }
    summaries = {
        condition: summarize(
            [indexed[condition][seed] for seed in SEEDS],
            bootstrap_seed=326000 + 100 * list(DTYPES).index(dtype_name) + CONDITIONS.index(condition),
        )
        for condition in CONDITIONS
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
            [indexed["full"][seed]["lyapunov_per_step"] - indexed[comparator][seed]["lyapunov_per_step"] for seed in SEEDS],
            dtype=np.float64,
        )
        contrasts[comparator] = {
            "mean_paired_lle_difference": float(np.mean(differences)),
            "paired_lle_difference_bootstrap_95ci": bootstrap_interval(
                differences, 327000 + 100 * list(DTYPES).index(dtype_name) + comparator_index, statistic="mean"
            ),
        }
    attraction = summaries["attraction_only"]
    sham = summaries["norm_matched_sham"]
    repulsion_gates = {
        "attraction_positive_lle_at_most_2": attraction["positive_lle_n"] <= 2,
        "sham_positive_lle_at_most_2": sham["positive_lle_n"] <= 2,
        "attraction_lle_ci_upper_le_0_002": attraction["median_lle_bootstrap_95ci"][1] <= 0.002,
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


def execute() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    device = torch.device("cuda:0")
    oracle = run_oracle(device)
    if not oracle["passed"]:
        raise RuntimeError(f"technical oracle failed: {oracle['gates']}")

    OUTPUT.mkdir(parents=True)
    parts = OUTPUT / "parts"
    parts.mkdir()
    source = Path(__file__).resolve()
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(source),
        "calibration_sha256": sha256(CALIBRATION),
        "oracle_core_sha256": sha256(ORACLE_CORE),
        "parameter_source_sha256": sha256(PARAMETER_SOURCE),
        "params": PARAMS.to_dict(),
        "seeds": SEEDS,
        "oracle_seeds": ORACLE_SEEDS,
        "conditions": CONDITIONS,
        "dtypes": list(DTYPES),
        "steps": STEPS,
        "burn_in": BURN_IN,
        "sample_every": SAMPLE_EVERY,
        "perturbation_rms": PERTURBATION_RMS,
        "expected_trajectory_count": 96,
        "state_update_equivalent": 409600,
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
    perturbation_checks = {}
    part_hashes = {}
    precision_results = {}
    for dtype_name, dtype in DTYPES.items():
        records, arrays, perturbation = run_precision(dtype_name, dtype, device, calibration)
        part = parts / f"{dtype_name}_trajectories.npz"
        np.savez_compressed(part, **arrays)
        part_hashes[dtype_name] = sha256(part)
        perturbation_checks[dtype_name] = perturbation
        all_records.extend(records)
        precision_results[dtype_name] = evaluate_precision(dtype_name, records)

    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device))
    technical_gates = {
        "oracle_passed": oracle["passed"],
        "trajectory_count_exact_96": len(all_records) == 96,
        "all_finite": all(row["finite"] for row in all_records),
        "all_ranges_valid": all(row["range_min"] >= 0.0 and row["range_max"] <= 1.0 for row in all_records),
        "fp64_perturbations_in_range": perturbation_checks["fp64"]["all_realized_perturbations_in_range"],
        "fp32_perturbations_in_range": perturbation_checks["fp32"]["all_realized_perturbations_in_range"],
        "peak_memory_at_most_8_gib": peak <= 8 * 1024**3,
        "model_forward_zero": True,
        "paid_cost_zero": True,
    }
    fp64_full = precision_results["fp64"]["summaries"]["full"]["median_lle"]
    fp32_full = precision_results["fp32"]["summaries"]["full"]["median_lle"]
    result = {
        "run_id": RUN_ID,
        "technical_complete": bool(all(technical_gates.values())),
        "technical_gates": technical_gates,
        "technical_oracle": oracle,
        "trajectory_count": len(all_records),
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": peak,
        "perturbation_checks": perturbation_checks,
        "precision_results": precision_results,
        "cross_dtype_secondary": {
            "full_median_lle_absolute_difference": abs(fp64_full - fp32_full),
            "fp64_full_median_lle": fp64_full,
            "fp32_full_median_lle": fp32_full,
        },
        "part_sha256": part_hashes,
        "records": all_records,
    }
    result["cross_backend_precision_replication_supported"] = bool(
        result["technical_complete"]
        and all(precision_results[name]["full_chaos_core_supported"] for name in DTYPES)
        and all(precision_results[name]["repulsion_necessity_supported"] for name in DTYPES)
    )
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {
            "run_id": RUN_ID,
            "status": "complete",
            "cross_backend_precision_replication_supported": result["cross_backend_precision_replication_supported"],
        },
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if sum([args.static_only, args.oracle_only, args.execute]) != 1:
        raise SystemExit("choose exactly one of --static-only, --oracle-only, --execute")

    static = {
        "run_id": RUN_ID,
        "output": str(OUTPUT),
        "output_exists": OUTPUT.exists(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256": sha256(Path(__file__).resolve()),
        "calibration_sha256": sha256(CALIBRATION),
        "oracle_core_sha256": sha256(ORACLE_CORE),
        "parameter_source_sha256": sha256(PARAMETER_SOURCE),
        "environment": torch_environment(),
    }
    if args.static_only:
        print(json.dumps(static, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.oracle_only:
        print(json.dumps(run_oracle(torch.device("cuda:0")), ensure_ascii=False, indent=2, sort_keys=True))
        return
    print(json.dumps(execute(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
