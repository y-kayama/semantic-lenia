from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3AA_ROOT = Path(__file__).resolve().parents[1]
LEGACY_IMPL = PROJECT_ROOT / "implementation" / "autonomous_v3"
if str(LEGACY_IMPL) not in sys.path:
    sys.path.insert(0, str(LEGACY_IMPL))

from av3_confirmatory_metrics import SELECTED_PARAMS  # noqa: E402
from run_av3e_llm_semantic_bridge import TASKS, extract_couplings  # noqa: E402
from run_av3f_field_to_llm_readout import (  # noqa: E402
    ALPHA,
    CALIBRATION_RESULT,
    MODEL,
    TEMPERATURE,
    build_role_geometry,
    token_specifications,
)
from semantic_lenia_autonomous import AutonomousSemanticLenia, initial_state  # noqa: E402


FEEDBACK_CALIBRATION = (
    PROJECT_ROOT
    / "runs"
    / "SL8B-AV3G0-LLM-TO-FIELD-FEEDBACK-CALIBRATION-20260827-001"
    / "result.json"
)
SOURCE = Path(__file__).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def package_snapshot() -> list[dict[str, str]]:
    rows = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name") or "UNKNOWN"
        rows.append({"name": name, "version": distribution.version})
    return sorted(rows, key=lambda row: (row["name"].lower(), row["version"]))


def package_fingerprint(rows: list[dict[str, str]]) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_calibrations() -> tuple[dict, dict]:
    field_payload = json.loads(CALIBRATION_RESULT.read_text(encoding="utf-8"))
    feedback_payload = json.loads(FEEDBACK_CALIBRATION.read_text(encoding="utf-8"))
    if field_payload["selected_readout_observable"] != "channel_mean_signed_force":
        raise RuntimeError("field readout calibration mismatch")
    if float(feedback_payload["selected_eta"]) != 0.01 or not feedback_payload["confirmation_eligible"]:
        raise RuntimeError("hidden feedback calibration mismatch")
    return field_payload["selected_calibration"], feedback_payload["hidden_projection_calibration"]


def burned_state(seed: int, coupling: np.ndarray, burn_in: int) -> np.ndarray:
    field = AutonomousSemanticLenia(SELECTED_PARAMS)
    field.coupling = coupling
    state = initial_state(SELECTED_PARAMS, seed)
    for _ in range(burn_in):
        state = field.step(state, "full")
    return state


def field_bias(
    field: AutonomousSemanticLenia,
    state: np.ndarray,
    task: str,
    field_calibration: dict,
    role_similarity,
    torch,
) -> tuple[np.ndarray, Any]:
    positive, negative = field.growth_components(state)
    mean_force = (positive + negative).mean(axis=(1, 2))
    mean = np.asarray(field_calibration[task]["mean"], dtype=np.float64)
    std = np.asarray(field_calibration[task]["std"], dtype=np.float64)
    readout = np.tanh(((mean_force - mean) / np.maximum(std, 1e-12)) / 2.0)
    coefficients = np.asarray([readout[0], readout[1], -readout[2]], dtype=np.float64) / 3.0
    bias = float(ALPHA) * torch.tensor(
        coefficients, device=role_similarity.device, dtype=torch.float32
    ) @ role_similarity
    return readout, bias


def expected_embedding(probability, embedding_weight) -> Any:
    return (probability.to(embedding_weight.dtype) @ embedding_weight).reshape(1, 1, -1)


def hidden_role_projection(hidden, centroid_np: np.ndarray, torch) -> np.ndarray:
    hidden_unit = torch.nn.functional.normalize(hidden.float(), dim=0)
    centroid = torch.tensor(centroid_np, device=hidden.device, dtype=torch.float32)
    return (centroid @ hidden_unit).detach().cpu().numpy().astype(np.float64)


def cache_length(cache: Any) -> int | None:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    try:
        return int(cache[0][0].shape[-2])
    except Exception:
        return None


def probability_observables(probability, top_k: int, torch) -> dict[str, Any]:
    values, ids = torch.topk(probability, k=top_k)
    entropy = -torch.sum(probability * torch.log(torch.clamp(probability, min=1e-30)))
    row_error = torch.abs(torch.sum(probability) - 1.0)
    return {
        "top_ids": ids.detach().cpu().numpy().astype(np.int64),
        "top_probabilities": values.detach().cpu().numpy().astype(np.float32),
        "entropy": float(entropy),
        "top1_margin": float(values[0] - values[1]),
        "row_sum_error": float(row_error),
    }


def initialize_prompt(
    model,
    prompt_ids,
    temperature: float,
    torch,
    counter: dict[str, int],
) -> dict[str, Any]:
    with torch.inference_mode():
        output = model(
            input_ids=prompt_ids,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        counter["model_forward"] += 1
        logits = output.logits[:, -1, :].float().squeeze(0)
        probability = torch.softmax(logits / temperature, dim=-1)
        prompt_embeddings = model.get_input_embeddings()(prompt_ids).detach()
        cache_returned = getattr(output, "past_key_values", None) is not None
    return {
        "logits": logits.detach(),
        "probability": probability.detach(),
        "prompt_embeddings": prompt_embeddings,
        "cache_returned": cache_returned,
    }


def fixed_forward(
    model,
    prompt_embeddings,
    candidate_embedding,
    bias,
    temperature: float,
    centroid_np: np.ndarray,
    top_k: int,
    torch,
    counter: dict[str, int],
) -> dict[str, Any]:
    inputs = torch.cat([prompt_embeddings, candidate_embedding], dim=1)
    with torch.inference_mode():
        output = model(
            inputs_embeds=inputs,
            past_key_values=None,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        counter["model_forward"] += 1
        logits = output.logits[:, -1, :].float().squeeze(0)
        probability = torch.softmax((logits + bias) / temperature, dim=-1)
        hidden = output.hidden_states[-1][:, -1, :].float().squeeze(0)
        next_embedding = expected_embedding(probability, model.get_input_embeddings().weight)
        role = hidden_role_projection(hidden, centroid_np, torch)
        observation = probability_observables(probability, top_k, torch)
        cache_returned = getattr(output, "past_key_values", None) is not None
    return {
        "logits": logits.detach(),
        "probability": probability.detach(),
        "hidden": hidden.detach(),
        "next_embedding": next_embedding.detach(),
        "hidden_role": role,
        "observation": observation,
        "input_length": int(inputs.shape[1]),
        "cache_returned": cache_returned,
    }


def initial_embedding_from_logits(logits, bias, temperature: float, embedding_weight, torch):
    probability = torch.softmax((logits + bias) / temperature, dim=-1)
    return expected_embedding(probability, embedding_weight).detach()


def trajectory_summary(arrays: dict[str, np.ndarray], prefix: str, steps: int) -> dict[str, Any]:
    tokens = arrays[f"{prefix}_observer_tokens"]
    switches = int(np.count_nonzero(tokens[1:] != tokens[:-1])) if len(tokens) > 1 else 0
    top_ids = arrays[f"{prefix}_top_ids"]
    top5_union = int(len(np.unique(top_ids[:, : min(5, top_ids.shape[1])])) if len(top_ids) else 0)
    probability_motion = arrays[f"{prefix}_consecutive_probability_tvd"]
    embedding_motion = arrays[f"{prefix}_consecutive_embedding_rms"]
    hidden_motion = arrays[f"{prefix}_consecutive_hidden_role_l2"]
    last_count = min(16, len(probability_motion))
    converged = bool(
        last_count > 0
        and np.max(probability_motion[-last_count:]) <= 1e-8
        and np.max(embedding_motion[-last_count:]) <= 1e-8
    )
    half = max(1, steps // 2)
    return {
        "unique_top1": int(len(np.unique(tokens))),
        "top1_switches": switches,
        "top5_union": top5_union,
        "probability_cumulative_path": float(np.sum(probability_motion)),
        "probability_late_mean_motion": float(np.mean(probability_motion[half:])),
        "embedding_cumulative_rms_path": float(np.sum(embedding_motion)),
        "hidden_role_cumulative_l2_path": float(np.sum(hidden_motion)),
        "last16_max_probability_motion": float(np.max(probability_motion[-last_count:])),
        "last16_max_embedding_motion": float(np.max(embedding_motion[-last_count:])),
        "fixed_point_candidate": converged,
        "final_observer_token_id": int(tokens[-1]),
    }


def minimum_long_lag_field_recurrence(
    states: np.ndarray, tail_count: int = 64, theiler: int = 8
) -> float | None:
    """Minimum pairwise field RMS in the tail, excluding nearby time points."""
    tail = states[-min(tail_count, len(states)) :].astype(np.float64, copy=False)
    minimum = math.inf
    for left in range(len(tail)):
        for right in range(left + theiler + 1, len(tail)):
            distance = float(np.sqrt(np.mean((tail[left] - tail[right]) ** 2)))
            minimum = min(minimum, distance)
    return None if not math.isfinite(minimum) else minimum


def run_fc_pair(
    model,
    tokenizer,
    torch,
    task: str,
    seed: int,
    condition: str,
    prompt_info: dict,
    prompt_initial: dict,
    coupling: np.ndarray,
    centroid_np: np.ndarray,
    role_similarity,
    field_calibration: dict,
    hidden_calibration: dict,
    config: dict,
    counter: dict[str, int],
) -> tuple[dict, dict[str, np.ndarray]]:
    steps = int(config["internal_steps"])
    top_k = int(config["top_k_saved"])
    temperature = float(config["temperature"])
    embedding_weight = model.get_input_embeddings().weight
    prompt_embeddings = prompt_initial["prompt_embeddings"]
    prompt_length = len(prompt_info["prompt_ids"])
    zero_bias = torch.zeros_like(prompt_initial["logits"])

    fields: list[AutonomousSemanticLenia | None]
    states: list[np.ndarray | None]
    readouts: list[np.ndarray]
    realized_embedding_perturbation = None
    if condition == "no_field":
        fields = [None, None]
        states = [None, None]
        base_embedding = initial_embedding_from_logits(
            prompt_initial["logits"], zero_bias, temperature, embedding_weight, torch
        )
        rng = np.random.Generator(np.random.PCG64(seed + 1_700_000))
        direction_np = rng.normal(size=base_embedding.shape).astype(np.float32)
        direction_np /= max(float(np.sqrt(np.mean(direction_np * direction_np))), 1e-30)
        direction = torch.tensor(direction_np, device=base_embedding.device, dtype=torch.float32)
        target = float(config["embedding_perturbation_rms"])
        twin_embedding = (base_embedding.float() + target * direction).to(base_embedding.dtype)
        realized_embedding_perturbation = float(
            torch.sqrt(torch.mean((twin_embedding.float() - base_embedding.float()) ** 2))
        )
        embeddings = [base_embedding.clone(), twin_embedding.detach()]
        readouts = [np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)]
    else:
        base_state = burned_state(seed, coupling, int(config["field_burn_in"]))
        rng = np.random.Generator(np.random.PCG64(seed + 900_000))
        direction = rng.normal(size=base_state.shape)
        direction /= max(float(np.sqrt(np.mean(direction * direction))), 1e-30)
        twin_state = np.clip(
            base_state + float(config["field_perturbation_rms"]) * direction,
            0.0,
            1.0,
        )
        fields = [AutonomousSemanticLenia(SELECTED_PARAMS), AutonomousSemanticLenia(SELECTED_PARAMS)]
        for field in fields:
            field.coupling = coupling
        states = [base_state, twin_state]
        embeddings = []
        readouts = []
        for branch in range(2):
            readout, bias = field_bias(
                fields[branch], states[branch], task, field_calibration, role_similarity, torch
            )
            readouts.append(readout)
            embeddings.append(
                initial_embedding_from_logits(
                    prompt_initial["logits"], bias, temperature, embedding_weight, torch
                )
            )

    lists: dict[str, list[Any]] = {}
    for prefix in ("primary", "twin"):
        for key in (
            "observer_tokens",
            "top_ids",
            "top_probabilities",
            "entropy",
            "top1_margin",
            "row_sum_error",
            "expected_embeddings",
            "hidden_role",
            "readout",
            "feedback_multiplier",
            "field_states",
            "input_length",
            "cache_returned",
            "consecutive_probability_tvd",
            "consecutive_embedding_rms",
            "consecutive_hidden_role_l2",
        ):
            lists[f"{prefix}_{key}"] = []
    pair_lists = {key: [] for key in ("probability_tvd", "embedding_rms", "hidden_role_l2", "readout_l2", "field_rms")}
    previous_probability = [None, None]
    previous_embedding = [None, None]
    previous_hidden_role = [None, None]
    finite = True

    for _ in range(steps):
        outputs = []
        step_readouts = []
        for branch in range(2):
            if condition == "no_field":
                readout = np.zeros(3, dtype=np.float64)
                bias = zero_bias
            else:
                readout, bias = field_bias(
                    fields[branch], states[branch], task, field_calibration, role_similarity, torch
                )
            output = fixed_forward(
                model,
                prompt_embeddings,
                embeddings[branch],
                bias,
                temperature,
                centroid_np,
                top_k,
                torch,
                counter,
            )
            outputs.append(output)
            step_readouts.append(readout)

        for branch, prefix in enumerate(("primary", "twin")):
            output = outputs[branch]
            role = output["hidden_role"]
            if condition == "no_field":
                multiplier = np.ones(3, dtype=np.float64)
                next_state = None
            else:
                h_mean = np.asarray(hidden_calibration[task]["mean"], dtype=np.float64)
                h_std = np.asarray(hidden_calibration[task]["std"], dtype=np.float64)
                u = np.tanh((role - h_mean) / np.maximum(2.0 * h_std, 1e-12))
                multiplier = np.exp(float(config["eta"]) * u)
                force = fields[branch].force(states[branch], condition)
                next_state = np.clip(
                    states[branch]
                    + SELECTED_PARAMS.dt * multiplier[:, None, None] * force,
                    0.0,
                    1.0,
                )
            probability_motion = (
                0.0
                if previous_probability[branch] is None
                else float(
                    0.5
                    * torch.sum(
                        torch.abs(output["probability"] - previous_probability[branch])
                    )
                )
            )
            embedding_motion = (
                0.0
                if previous_embedding[branch] is None
                else float(
                    torch.sqrt(
                        torch.mean(
                            (
                                output["next_embedding"].float()
                                - previous_embedding[branch].float()
                            )
                            ** 2
                        )
                    )
                )
            )
            hidden_motion = (
                0.0
                if previous_hidden_role[branch] is None
                else float(np.linalg.norm(role - previous_hidden_role[branch]))
            )
            observation = output["observation"]
            lists[f"{prefix}_observer_tokens"].append(int(observation["top_ids"][0]))
            lists[f"{prefix}_top_ids"].append(observation["top_ids"])
            lists[f"{prefix}_top_probabilities"].append(observation["top_probabilities"])
            lists[f"{prefix}_entropy"].append(observation["entropy"])
            lists[f"{prefix}_top1_margin"].append(observation["top1_margin"])
            lists[f"{prefix}_row_sum_error"].append(observation["row_sum_error"])
            lists[f"{prefix}_expected_embeddings"].append(
                output["next_embedding"].float().cpu().numpy()[0, 0].astype(np.float32)
            )
            lists[f"{prefix}_hidden_role"].append(role.astype(np.float32))
            lists[f"{prefix}_readout"].append(step_readouts[branch].astype(np.float32))
            lists[f"{prefix}_feedback_multiplier"].append(multiplier.astype(np.float32))
            if next_state is not None:
                lists[f"{prefix}_field_states"].append(next_state.astype(np.float32))
            lists[f"{prefix}_input_length"].append(output["input_length"])
            lists[f"{prefix}_cache_returned"].append(output["cache_returned"])
            lists[f"{prefix}_consecutive_probability_tvd"].append(probability_motion)
            lists[f"{prefix}_consecutive_embedding_rms"].append(embedding_motion)
            lists[f"{prefix}_consecutive_hidden_role_l2"].append(hidden_motion)
            finite = finite and bool(
                torch.isfinite(output["logits"]).all()
                and torch.isfinite(output["probability"]).all()
                and torch.isfinite(output["next_embedding"]).all()
                and np.all(np.isfinite(role))
                and np.all(np.isfinite(multiplier))
                and (next_state is None or np.all(np.isfinite(next_state)))
            )
            previous_probability[branch] = output["probability"]
            previous_embedding[branch] = output["next_embedding"]
            previous_hidden_role[branch] = role.copy()
            embeddings[branch] = output["next_embedding"]
            if next_state is not None:
                states[branch] = next_state

        pair_lists["probability_tvd"].append(
            float(0.5 * torch.sum(torch.abs(outputs[0]["probability"] - outputs[1]["probability"])))
        )
        pair_lists["embedding_rms"].append(
            float(
                torch.sqrt(
                    torch.mean(
                        (outputs[0]["next_embedding"].float() - outputs[1]["next_embedding"].float())
                        ** 2
                    )
                )
            )
        )
        pair_lists["hidden_role_l2"].append(
            float(np.linalg.norm(outputs[0]["hidden_role"] - outputs[1]["hidden_role"]))
        )
        pair_lists["readout_l2"].append(float(np.linalg.norm(step_readouts[0] - step_readouts[1])))
        pair_lists["field_rms"].append(
            0.0
            if condition == "no_field"
            else float(np.sqrt(np.mean((states[0] - states[1]) ** 2)))
        )

    arrays: dict[str, np.ndarray] = {}
    for key, values in lists.items():
        if key.endswith("cache_returned"):
            arrays[key] = np.asarray(values, dtype=np.bool_)
        elif key.endswith("observer_tokens") or key.endswith("top_ids") or key.endswith("input_length"):
            arrays[key] = np.asarray(values, dtype=np.int64)
        else:
            arrays[key] = np.asarray(values, dtype=np.float32)
    for key, values in pair_lists.items():
        arrays[key] = np.asarray(values, dtype=np.float64)

    summaries = {
        prefix: trajectory_summary(arrays, prefix, steps) for prefix in ("primary", "twin")
    }
    primary_recurrence = None
    twin_recurrence = None
    if condition != "no_field":
        primary_recurrence = minimum_long_lag_field_recurrence(
            arrays["primary_field_states"], tail_count=64, theiler=int(config["long_lag_theiler"])
        )
        twin_recurrence = minimum_long_lag_field_recurrence(
            arrays["twin_field_states"], tail_count=64, theiler=int(config["long_lag_theiler"])
        )
    distance = arrays["field_rms"]
    lambda_count = min(64, len(distance))
    field_lambda = None
    if condition != "no_field":
        field_lambda = float(
            np.polyfit(
                np.arange(1, lambda_count + 1),
                np.log(
                    np.maximum(distance[:lambda_count], 1e-300)
                    / float(config["field_perturbation_rms"])
                ),
                1,
            )[0]
        )
    half = max(1, steps // 2)
    record = {
        "part_type": "fixed_context_pair",
        "pair_id": f"{task}_{condition}_s{seed}",
        "task": task,
        "prompt": TASKS[task]["prompt"],
        "prompt_ids": prompt_info["prompt_ids"],
        "prompt_length": prompt_length,
        "expected_input_length": prompt_length + 1,
        "seed": seed,
        "condition": condition,
        "branches": 2,
        "steps": steps,
        "forward_count": 2 * steps,
        "fixed_context": True,
        "use_cache": False,
        "persisted_or_reused_cache_count": 0,
        "returned_cache_count": int(
            np.count_nonzero(arrays["primary_cache_returned"])
            + np.count_nonzero(arrays["twin_cache_returned"])
        ),
        "input_length_constant_both": bool(
            np.all(arrays["primary_input_length"] == prompt_length + 1)
            and np.all(arrays["twin_input_length"] == prompt_length + 1)
        ),
        "finite": finite,
        "maximum_probability_row_sum_error": float(
            max(arrays["primary_row_sum_error"].max(), arrays["twin_row_sum_error"].max())
        ),
        "realized_embedding_perturbation_rms": realized_embedding_perturbation,
        "maximum_probability_tvd": float(arrays["probability_tvd"].max()),
        "maximum_expected_embedding_rms": float(arrays["embedding_rms"].max()),
        "maximum_hidden_role_l2": float(arrays["hidden_role_l2"].max()),
        "maximum_readout_l2": float(arrays["readout_l2"].max()),
        "maximum_field_rms": float(arrays["field_rms"].max()),
        "endpoint_field_rms": float(arrays["field_rms"][-1]),
        "field_lambda_first_window": field_lambda,
        "late_mean_log10_probability_tvd_plus_1e_12": float(
            np.mean(np.log10(arrays["probability_tvd"][half:] + 1e-12))
        ),
        "primary_minimum_last64_longlag_field_rms": primary_recurrence,
        "twin_minimum_last64_longlag_field_rms": twin_recurrence,
        "primary_near_periodic_last64": None
        if primary_recurrence is None
        else primary_recurrence < float(config["long_lag_recurrence_rms_threshold"]),
        "twin_near_periodic_last64": None
        if twin_recurrence is None
        else twin_recurrence < float(config["long_lag_recurrence_rms_threshold"]),
        "range_min": None
        if condition == "no_field"
        else float(
            min(arrays["primary_field_states"].min(), arrays["twin_field_states"].min())
        ),
        "range_max": None
        if condition == "no_field"
        else float(
            max(arrays["primary_field_states"].max(), arrays["twin_field_states"].max())
        ),
        "primary_summary": summaries["primary"],
        "twin_summary": summaries["twin"],
        "final_primary_token_piece": tokenizer.decode(
            [summaries["primary"]["final_observer_token_id"]],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
        "final_twin_token_piece": tokenizer.decode(
            [summaries["twin"]["final_observer_token_id"]],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
    }
    return record, arrays


def run_fc0(
    model,
    tokenizer,
    torch,
    task: str,
    prompt_info: dict,
    prompt_initial: dict,
    centroid_np: np.ndarray,
    config: dict,
    counter: dict[str, int],
) -> tuple[dict, dict[str, np.ndarray]]:
    steps = int(config["internal_steps"])
    top_k = int(config["top_k_saved"])
    temperature = float(config["temperature"])
    zero_bias = torch.zeros_like(prompt_initial["logits"])
    embedding = initial_embedding_from_logits(
        prompt_initial["logits"], zero_bias, temperature, model.get_input_embeddings().weight, torch
    )
    reference = None
    logits_difference = []
    probability_difference = []
    hidden_difference = []
    observer_tokens = []
    top_ids = []
    top_probabilities = []
    entropy = []
    input_lengths = []
    cache_returned = []
    finite = True
    for _ in range(steps):
        output = fixed_forward(
            model,
            prompt_initial["prompt_embeddings"],
            embedding,
            zero_bias,
            temperature,
            centroid_np,
            top_k,
            torch,
            counter,
        )
        if reference is None:
            reference = {
                "logits": output["logits"].clone(),
                "probability": output["probability"].clone(),
                "hidden": output["hidden"].clone(),
            }
        logits_difference.append(float(torch.max(torch.abs(output["logits"] - reference["logits"]))))
        probability_difference.append(
            float(torch.max(torch.abs(output["probability"] - reference["probability"])))
        )
        hidden_difference.append(float(torch.max(torch.abs(output["hidden"] - reference["hidden"]))))
        observer_tokens.append(int(output["observation"]["top_ids"][0]))
        top_ids.append(output["observation"]["top_ids"])
        top_probabilities.append(output["observation"]["top_probabilities"])
        entropy.append(output["observation"]["entropy"])
        input_lengths.append(output["input_length"])
        cache_returned.append(output["cache_returned"])
        finite = finite and bool(
            torch.isfinite(output["logits"]).all()
            and torch.isfinite(output["probability"]).all()
            and torch.isfinite(output["hidden"]).all()
        )
        # Frozen-copy oracle: deliberately do not replace embedding with next_embedding.

    arrays = {
        "logit_max_abs_difference_from_step1": np.asarray(logits_difference, dtype=np.float64),
        "probability_max_abs_difference_from_step1": np.asarray(probability_difference, dtype=np.float64),
        "hidden_max_abs_difference_from_step1": np.asarray(hidden_difference, dtype=np.float64),
        "observer_tokens": np.asarray(observer_tokens, dtype=np.int64),
        "top_ids": np.asarray(top_ids, dtype=np.int64),
        "top_probabilities": np.asarray(top_probabilities, dtype=np.float32),
        "entropy": np.asarray(entropy, dtype=np.float32),
        "input_length": np.asarray(input_lengths, dtype=np.int64),
        "cache_returned": np.asarray(cache_returned, dtype=np.bool_),
    }
    record = {
        "part_type": "frozen_copy_oracle",
        "trajectory_id": f"{task}_fc0",
        "task": task,
        "prompt": TASKS[task]["prompt"],
        "prompt_ids": prompt_info["prompt_ids"],
        "prompt_length": len(prompt_info["prompt_ids"]),
        "expected_input_length": len(prompt_info["prompt_ids"]) + 1,
        "steps": steps,
        "forward_count": steps,
        "fixed_context": True,
        "use_cache": False,
        "persisted_or_reused_cache_count": 0,
        "returned_cache_count": int(np.count_nonzero(arrays["cache_returned"])),
        "input_length_constant": bool(
            np.all(arrays["input_length"] == len(prompt_info["prompt_ids"]) + 1)
        ),
        "finite": finite,
        "maximum_logit_difference": float(arrays["logit_max_abs_difference_from_step1"].max()),
        "maximum_probability_difference": float(
            arrays["probability_max_abs_difference_from_step1"].max()
        ),
        "maximum_hidden_difference": float(arrays["hidden_max_abs_difference_from_step1"].max()),
        "unique_observer_tokens": int(len(np.unique(arrays["observer_tokens"]))),
        "final_token_id": int(arrays["observer_tokens"][-1]),
        "final_token_piece": tokenizer.decode(
            [int(arrays["observer_tokens"][-1])],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
    }
    return record, arrays


def run_ar(
    model,
    tokenizer,
    torch,
    task: str,
    seed: int,
    arm: str,
    prompt_info: dict,
    coupling: np.ndarray,
    centroid_np: np.ndarray,
    role_similarity,
    field_calibration: dict,
    hidden_calibration: dict,
    config: dict,
    counter: dict[str, int],
) -> tuple[dict, dict[str, np.ndarray]]:
    steps = int(config["autoregressive_steps"])
    current = torch.tensor([prompt_info["prompt_ids"]], dtype=torch.long, device=model.device)
    cache = None
    tokens = []
    cache_before = []
    cache_after = []
    hidden_roles = []
    input_lengths = []
    if arm == "AR1":
        field = AutonomousSemanticLenia(SELECTED_PARAMS)
        field.coupling = coupling
        state = burned_state(seed, coupling, int(config["field_burn_in"]))
    else:
        field = None
        state = None
    for _ in range(steps):
        before = cache_length(cache)
        if arm == "AR1":
            _, bias = field_bias(field, state, task, field_calibration, role_similarity, torch)
        else:
            bias = None
        with torch.inference_mode():
            output = model(
                input_ids=current,
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            counter["model_forward"] += 1
            logits = output.logits[:, -1, :].float().squeeze(0)
            applied = logits if bias is None else logits + bias
            probability = torch.softmax(applied / float(config["temperature"]), dim=-1)
            token = int(torch.argmax(probability))
            hidden = output.hidden_states[-1][:, -1, :].float().squeeze(0)
            role = hidden_role_projection(hidden, centroid_np, torch)
        cache = output.past_key_values
        after = cache_length(cache)
        if arm == "AR1":
            h_mean = np.asarray(hidden_calibration[task]["mean"], dtype=np.float64)
            h_std = np.asarray(hidden_calibration[task]["std"], dtype=np.float64)
            u = np.tanh((role - h_mean) / np.maximum(2.0 * h_std, 1e-12))
            multiplier = np.exp(float(config["eta"]) * u)
            state = np.clip(
                state
                + SELECTED_PARAMS.dt
                * multiplier[:, None, None]
                * field.force(state, "full"),
                0.0,
                1.0,
            )
        tokens.append(token)
        cache_before.append(-1 if before is None else before)
        cache_after.append(-1 if after is None else after)
        hidden_roles.append(role.astype(np.float32))
        input_lengths.append(int(current.shape[1]))
        current = torch.tensor([[token]], dtype=torch.long, device=model.device)
        del output
    arrays = {
        "tokens": np.asarray(tokens, dtype=np.int64),
        "cache_length_before": np.asarray(cache_before, dtype=np.int64),
        "cache_length_after": np.asarray(cache_after, dtype=np.int64),
        "hidden_role": np.asarray(hidden_roles, dtype=np.float32),
        "input_length": np.asarray(input_lengths, dtype=np.int64),
    }
    record = {
        "part_type": "autoregressive",
        "trajectory_id": f"{task}_{arm}_s{seed}",
        "task": task,
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "forward_count": steps,
        "fixed_context": False,
        "use_cache": True,
        "cache_growth_observed": bool(arrays["cache_length_after"][-1] > arrays["cache_length_after"][0]),
        "final_cache_length": int(arrays["cache_length_after"][-1]),
        "tokens": tokens,
        "continuation": tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
        "first_token_id": int(tokens[0]),
        "first_token_piece": tokenizer.decode(
            [tokens[0]], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "last_token_id": int(tokens[-1]),
        "last_token_piece": tokenizer.decode(
            [tokens[-1]], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
    }
    del cache
    return record, arrays


def write_part(parts: Path, identifier: str, record: dict, arrays: dict[str, np.ndarray]) -> dict:
    npz_path = parts / f"{identifier}.npz"
    json_path = parts / f"{identifier}.json"
    atomic_npz(npz_path, **arrays)
    record = dict(record)
    record["arrays_file"] = str(npz_path.relative_to(parts.parent))
    record["arrays_sha256"] = sha256_file(npz_path)
    atomic_json(json_path, record)
    record["record_file"] = str(json_path.relative_to(parts.parent))
    record["record_sha256"] = sha256_file(json_path)
    return record


def bootstrap_mean_interval(values: list[float], seed: int, draws: int) -> dict[str, float]:
    sample = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.mean(rng.choice(sample, size=(draws, len(sample)), replace=True), axis=1)
    return {
        "n": int(len(sample)),
        "mean": float(np.mean(sample)),
        "ci95_lower": float(np.quantile(means, 0.025)),
        "ci95_upper": float(np.quantile(means, 0.975)),
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
    }


def analyze(records: list[dict], config: dict, peak: int, initial_free: int, counter: dict[str, int]) -> dict:
    fc_pairs = [row for row in records if row["part_type"] == "fixed_context_pair"]
    fc0 = [row for row in records if row["part_type"] == "frozen_copy_oracle"]
    ar = [row for row in records if row["part_type"] == "autoregressive"]
    by_condition = {
        condition: [row for row in fc_pairs if row["condition"] == condition]
        for condition in ("no_field", "full", "attraction_only", "norm_matched_sham")
    }
    full = by_condition["full"]
    no_field = by_condition["no_field"]
    steps = int(config["internal_steps"])
    expected_forward_count = 17154
    technical = {
        "model_forward_count_exact_17154": counter["model_forward"] == expected_forward_count,
        "fixed_pair_count_exact_64": len(fc_pairs) == 64,
        "fc0_count_exact_2": len(fc0) == 2,
        "autoregressive_count_exact_4": len(ar) == 4,
        "part_count_exact_70": len(records) == 70,
        "all_fixed_context_steps_complete": all(row["steps"] == steps for row in fc_pairs + fc0),
        "all_fixed_input_lengths_constant": all(
            row.get("input_length_constant_both", row.get("input_length_constant", False))
            for row in fc_pairs + fc0
        ),
        "all_fixed_use_cache_false": all(row["use_cache"] is False for row in fc_pairs + fc0),
        "all_fixed_persisted_or_reused_cache_zero": all(
            row["persisted_or_reused_cache_count"] == 0 for row in fc_pairs + fc0
        ),
        "all_fixed_returned_cache_zero": all(row["returned_cache_count"] == 0 for row in fc_pairs + fc0),
        "fc0_logit_repeat_within_limit": len(fc0) == 2 and all(
            row["maximum_logit_difference"] <= float(config["fc0_max_allowed_logit_difference"])
            for row in fc0
        ),
        "fc0_probability_repeat_within_limit": len(fc0) == 2 and all(
            row["maximum_probability_difference"] <= float(config["fc0_max_allowed_probability_difference"])
            for row in fc0
        ),
        "fc0_hidden_repeat_within_limit": len(fc0) == 2 and all(
            row["maximum_hidden_difference"] <= float(config["fc0_max_allowed_hidden_difference"])
            for row in fc0
        ),
        "fc0_observer_token_constant": len(fc0) == 2 and all(row["unique_observer_tokens"] == 1 for row in fc0),
        "no_field_realized_embedding_perturbation_positive": len(no_field) == 16 and all(
            row["realized_embedding_perturbation_rms"] is not None
            and row["realized_embedding_perturbation_rms"] > 0.0
            for row in no_field
        ),
        "all_finite": all(row["finite"] for row in fc_pairs + fc0),
        "probability_row_sum_error_all_le_1e_5": all(
            row["maximum_probability_row_sum_error"] <= 1e-5 for row in fc_pairs
        ),
        "all_field_ranges_valid": all(
            row["range_min"] >= 0.0 and row["range_max"] <= 1.0
            for row in fc_pairs if row["condition"] != "no_field"
        ),
        "ar_cache_growth_observed_all": len(ar) == 4 and all(row["cache_growth_observed"] for row in ar),
        "initial_free_vram_at_least_24gib": initial_free >= int(config["free_vram_min_bytes"]),
        "peak_allocation_at_most_28gib": peak <= int(config["peak_allocation_max_bytes"]),
    }

    gate_b_rows = {}
    for row in full:
        summary = row["primary_summary"]
        components = {
            "unique_top1": summary["unique_top1"] >= int(config["gate_b_unique_top1_min"]),
            "top1_switches": summary["top1_switches"] >= int(config["gate_b_top1_switches_min"]),
            "probability_path": summary["probability_cumulative_path"] >= float(config["gate_b_probability_path_min"]),
            "hidden_role_path": summary["hidden_role_cumulative_l2_path"] >= float(config["gate_b_hidden_role_path_min"]),
            "not_fixed_point_candidate": not summary["fixed_point_candidate"],
        }
        gate_b_rows[row["pair_id"]] = {"summary": summary, "components": components, "pass": all(components.values())}
    gate_b_count = sum(int(row["pass"]) for row in gate_b_rows.values())
    gate_b = {
        "required_count": int(config["gate_b_required_count"]),
        "passing_count": gate_b_count,
        "total_count": len(gate_b_rows),
        "pass": len(gate_b_rows) == 16 and gate_b_count >= int(config["gate_b_required_count"]),
        "trajectories": gate_b_rows,
    }

    gate_c_counts = {
        "lambda64_gt_0_02": sum(row["field_lambda_first_window"] > float(config["positive_lambda_threshold"]) for row in full),
        "maximum_probability_tvd_gt_1e_6": sum(row["maximum_probability_tvd"] > float(config["probability_tvd_threshold"]) for row in full),
        "maximum_hidden_role_l2_gt_1e_5": sum(row["maximum_hidden_role_l2"] > float(config["hidden_role_l2_threshold"]) for row in full),
        "maximum_expected_embedding_rms_gt_1e_6": sum(row["maximum_expected_embedding_rms"] > float(config["embedding_rms_threshold"]) for row in full),
        "last64_not_near_periodic": sum(row["primary_near_periodic_last64"] is False for row in full),
    }
    gate_c_components = {
        "lambda64_14_of_16": gate_c_counts["lambda64_gt_0_02"] >= 14,
        "maximum_probability_tvd_14_of_16": gate_c_counts["maximum_probability_tvd_gt_1e_6"] >= 14,
        "maximum_hidden_role_l2_12_of_16": gate_c_counts["maximum_hidden_role_l2_gt_1e_5"] >= 12,
        "maximum_expected_embedding_rms_12_of_16": gate_c_counts["maximum_expected_embedding_rms_gt_1e_6"] >= 12,
        "last64_not_near_periodic_16_of_16": gate_c_counts["last64_not_near_periodic"] == 16,
    }
    gate_c = {"counts": gate_c_counts, "components": gate_c_components, "pass": len(full) == 16 and all(gate_c_components.values())}

    lookup = {(row["task"], row["seed"], row["condition"]): row for row in fc_pairs}
    differences: dict[str, list[float]] = {
        "lambda_full_minus_attraction": [], "lambda_full_minus_sham": [],
        "late_probability_full_minus_attraction": [], "late_probability_full_minus_sham": [],
    }
    for row in full:
        key = (row["task"], row["seed"])
        attraction = lookup[key + ("attraction_only",)]
        sham = lookup[key + ("norm_matched_sham",)]
        differences["lambda_full_minus_attraction"].append(row["field_lambda_first_window"] - attraction["field_lambda_first_window"])
        differences["lambda_full_minus_sham"].append(row["field_lambda_first_window"] - sham["field_lambda_first_window"])
        differences["late_probability_full_minus_attraction"].append(row["late_mean_log10_probability_tvd_plus_1e_12"] - attraction["late_mean_log10_probability_tvd_plus_1e_12"])
        differences["late_probability_full_minus_sham"].append(row["late_mean_log10_probability_tvd_plus_1e_12"] - sham["late_mean_log10_probability_tvd_plus_1e_12"])
    bootstrap = {
        name: bootstrap_mean_interval(
            values, int(config["bootstrap_seeds"][name]), int(config["bootstrap_draws"])
        ) for name, values in differences.items()
    }
    gate_d_components = {name + "_ci95_lower_gt_0": interval["ci95_lower"] > 0.0 for name, interval in bootstrap.items()}
    gate_d = {"paired_differences": differences, "bootstrap": bootstrap, "components": gate_d_components, "pass": all(gate_d_components.values())}

    gate_e = {}
    for task in config["tasks"]:
        task_full = [row for row in full if row["task"] == task]
        ar0 = next(row for row in ar if row["task"] == task and row["arm"] == "AR0")
        ar1 = next(row for row in ar if row["task"] == task and row["arm"] == "AR1")
        full_tokens = [row["primary_summary"]["final_observer_token_id"] for row in task_full]
        gate_e[task] = {
            "ar0_first_token_id": ar0["first_token_id"],
            "ar1_first_token_id": ar1["first_token_id"],
            "fc2_final_token_ids": full_tokens,
            "fc2_different_from_ar0_count": sum(token != ar0["first_token_id"] for token in full_tokens),
            "fc2_different_from_ar1_count": sum(token != ar1["first_token_id"] for token in full_tokens),
            "fc2_match_rate": {
                condition: float(np.mean([
                    lookup[(task, row["seed"], condition)]["primary_summary"]["final_observer_token_id"]
                    == row["primary_summary"]["final_observer_token_id"] for row in task_full
                ])) for condition in ("no_field", "attraction_only", "norm_matched_sham")
            },
        }

    technical_pass = all(technical.values())
    if not technical_pass:
        classification = "technical failure"
    elif not gate_b["pass"]:
        classification = "fixed-context latent exploration not supported"
    elif not gate_c["pass"]:
        classification = "latent exploration supported; perturbation transmission not supported"
    elif not gate_d["pass"]:
        classification = "latent exploration and sensitivity supported; repulsion specificity not supported"
    else:
        classification = "fixed-context Semantic Lenia-LLM latent exploration with repulsion-sensitive perturbation dynamics supported"
    return {
        "classification": classification,
        "technical_gates": technical,
        "technical_pass": technical_pass,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "gate_d": gate_d,
        "gate_e_secondary": gate_e,
        "counts": {"records": len(records), "fixed_pairs": len(fc_pairs), "fc0": len(fc0), "autoregressive": len(ar), "model_forward": counter["model_forward"]},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    config_path = args.config.resolve()
    protocol_path = args.protocol.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["stage"] != "confirmation":
        raise ValueError("this source revision is locked to the v3-AA2 confirmation")
    if float(config["alpha"]) != float(ALPHA) or float(config["temperature"]) != float(TEMPERATURE):
        raise RuntimeError("frozen v3-H alpha/temperature mismatch")
    if Path(MODEL).name != config["model_revision"]:
        raise RuntimeError("model revision mismatch")
    if not config["local_files_only"] or config["network_allowed"] or config["paid_compute_allowed"]:
        raise RuntimeError("local-only safety configuration mismatch")

    run_dir = V3AA_ROOT / "runs" / config["run_id"]
    if run_dir.exists():
        raise RuntimeError(f"immutable run directory exists: {run_dir}")
    run_dir.mkdir(parents=True)
    parts = run_dir / "parts"
    parts.mkdir()

    packages_before = package_snapshot()
    package_hash_before = package_fingerprint(packages_before)
    field_calibration, hidden_calibration = load_calibrations()
    coupling_metadata, couplings = extract_couplings()
    inputs = {
        "protocol": {"path": str(protocol_path), "sha256": sha256_file(protocol_path)},
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "collaborator_audit_snapshot": {
            "path": str(V3AA_ROOT / "source_inputs" / "<INTERNAL_AUDIT_MEMO_20260912.md>"),
            "sha256": sha256_file(V3AA_ROOT / "source_inputs" / "<INTERNAL_AUDIT_MEMO_20260912.md>"),
        },
        "draft_snapshot": {
            "path": str(
                V3AA_ROOT
                / "source_inputs"
                / "<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>"
            ),
            "sha256": sha256_file(
                V3AA_ROOT
                / "source_inputs"
                / "<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>"
            ),
        },
        "field_calibration": {"path": str(CALIBRATION_RESULT), "sha256": sha256_file(CALIBRATION_RESULT)},
        "hidden_calibration": {"path": str(FEEDBACK_CALIBRATION), "sha256": sha256_file(FEEDBACK_CALIBRATION)},
        "semantic_lenia_source": {
            "path": str(LEGACY_IMPL / "semantic_lenia_autonomous.py"),
            "sha256": sha256_file(LEGACY_IMPL / "semantic_lenia_autonomous.py"),
        },
        "selected_parameter_source": {
            "path": str(LEGACY_IMPL / "av3_confirmatory_metrics.py"),
            "sha256": sha256_file(LEGACY_IMPL / "av3_confirmatory_metrics.py"),
        },
        "semantic_bridge_source": {
            "path": str(LEGACY_IMPL / "run_av3e_llm_semantic_bridge.py"),
            "sha256": sha256_file(LEGACY_IMPL / "run_av3e_llm_semantic_bridge.py"),
        },
        "readout_source": {
            "path": str(LEGACY_IMPL / "run_av3f_field_to_llm_readout.py"),
            "sha256": sha256_file(LEGACY_IMPL / "run_av3f_field_to_llm_readout.py"),
        },
        "model": coupling_metadata,
    }
    run_lock = {
        "run_id": config["run_id"],
        "created_utc": utc_now(),
        "status": "RUNNING",
        "config": config,
        "selected_parameters": SELECTED_PARAMS.to_dict(),
        "inputs": inputs,
        "package_snapshot_before": packages_before,
        "package_fingerprint_before": package_hash_before,
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "safety": {
            "network": 0,
            "model_download": 0,
            "package_change": 0,
            "paid_cost_jpy": 0,
            "local_gpu_authorized": True,
        },
    }
    atomic_json(run_dir / "run_lock.json", run_lock)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.empty_cache()
    initial_free, initial_total = torch.cuda.mem_get_info()
    gpu_preflight = {
        "checked_utc": utc_now(),
        "cuda_available": True,
        "device": torch.cuda.get_device_name(0),
        "initial_free_bytes": int(initial_free),
        "initial_total_bytes": int(initial_total),
        "required_free_bytes": int(config["free_vram_min_bytes"]),
        "free_vram_gate": int(initial_free) >= int(config["free_vram_min_bytes"]),
        "model_path_exists": Path(MODEL).is_dir(),
        "model_revision_match": Path(MODEL).name == config["model_revision"],
        "local_files_only": True,
        "network": 0,
        "paid_cost_jpy": 0,
    }
    atomic_json(run_dir / "gpu_preflight.json", gpu_preflight)
    if not all(
        gpu_preflight[key]
        for key in ("free_vram_gate", "model_path_exists", "model_revision_match", "local_files_only")
    ):
        raise RuntimeError(f"GPU preflight failed: {gpu_preflight}")

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    specifications = token_specifications(tokenizer)
    centroids, similarities = build_role_geometry(model, specifications, torch)
    counter = {"model_forward": 0}
    records = []

    try:
        for task in config["tasks"]:
            prompt_ids = torch.tensor(
                [specifications[task]["prompt_ids"]], dtype=torch.long, device=model.device
            )
            initial = initialize_prompt(
                model, prompt_ids, float(config["temperature"]), torch, counter
            )
            if initial["cache_returned"]:
                raise RuntimeError("prompt initialization unexpectedly returned cache with use_cache=False")

            fc0_record, fc0_arrays = run_fc0(
                model,
                tokenizer,
                torch,
                task,
                specifications[task],
                initial,
                centroids[task],
                config,
                counter,
            )
            records.append(write_part(parts, f"{task}_FC0", fc0_record, fc0_arrays))
            atomic_json(
                run_dir / "progress.json",
                {"updated_utc": utc_now(), "records": len(records), "model_forward": counter["model_forward"]},
            )

            for condition, arm_name in (
                ("no_field", "FC1"),
                ("full", "FC2"),
                ("attraction_only", "FC3"),
                ("norm_matched_sham", "FC4"),
            ):
                for seed in config["seeds"]:
                    record, arrays = run_fc_pair(
                        model,
                        tokenizer,
                        torch,
                        task,
                        int(seed),
                        condition,
                        specifications[task],
                        initial,
                        couplings[task],
                        centroids[task],
                        similarities[task],
                        field_calibration,
                        hidden_calibration,
                        config,
                        counter,
                    )
                    record["arm"] = arm_name
                    records.append(
                        write_part(parts, f"{task}_{arm_name}_s{seed}", record, arrays)
                    )
                    atomic_json(
                        run_dir / "progress.json",
                        {
                            "updated_utc": utc_now(),
                            "records": len(records),
                            "model_forward": counter["model_forward"],
                        },
                    )

            for arm in ("AR0", "AR1"):
                for seed in config["ar_reference_seeds"]:
                    record, arrays = run_ar(
                        model,
                        tokenizer,
                        torch,
                        task,
                        int(seed),
                        arm,
                        specifications[task],
                        couplings[task],
                        centroids[task],
                        similarities[task],
                        field_calibration,
                        hidden_calibration,
                        config,
                        counter,
                    )
                    records.append(write_part(parts, f"{task}_{arm}_s{seed}", record, arrays))
                    atomic_json(
                        run_dir / "progress.json",
                        {
                            "updated_utc": utc_now(),
                            "records": len(records),
                            "model_forward": counter["model_forward"],
                        },
                    )

        peak = int(torch.cuda.max_memory_allocated())
        analysis = analyze(records, config, peak, int(initial_free), counter)
        packages_after = package_snapshot()
        package_hash_after = package_fingerprint(packages_after)
        part_jsons = sorted(parts.glob("*.json"))
        part_npzs = sorted(parts.glob("*.npz"))
        artifact_integrity = {
            "part_json_count": len(part_jsons),
            "part_npz_count": len(part_npzs),
            "part_json_count_exact_70": len(part_jsons) == 70,
            "part_npz_count_exact_70": len(part_npzs) == 70,
            "recorded_npz_hashes_match": all(
                sha256_file(run_dir / row["arrays_file"]) == row["arrays_sha256"] for row in records
            ),
            "recorded_json_hashes_match": all(
                sha256_file(run_dir / row["record_file"]) == row["record_sha256"] for row in records
            ),
            "package_fingerprint_unchanged": package_hash_before == package_hash_after,
            "package_fingerprint_after": package_hash_after,
        }
        analysis["technical_gates"].update(
            {
                "part_json_count_exact_70": artifact_integrity["part_json_count_exact_70"],
                "part_npz_count_exact_70": artifact_integrity["part_npz_count_exact_70"],
                "recorded_npz_hashes_match": artifact_integrity["recorded_npz_hashes_match"],
                "recorded_json_hashes_match": artifact_integrity["recorded_json_hashes_match"],
                "package_fingerprint_unchanged": artifact_integrity["package_fingerprint_unchanged"],
            }
        )
        analysis["technical_pass"] = all(analysis["technical_gates"].values())
        result = {
            "run_id": config["run_id"],
            "completed_utc": utc_now(),
            "elapsed_seconds": time.time() - start,
            "classification": analysis["classification"],
            "analysis": analysis,
            "artifact_integrity": artifact_integrity,
            "records": records,
            "gpu": {
                "device": torch.cuda.get_device_name(0),
                "peak_allocated_bytes": peak,
                "initial_free_bytes": int(initial_free),
            },
            "safety": {
                "network": 0,
                "model_download": 0,
                "package_change": 0,
                "paid_cost_jpy": 0,
                "gpu": "local authorized GPU",
            },
            "claim_boundary": {
                "finite_horizon_confirmation_only": True,
                "does_not_prove_thought_or_consciousness": True,
                "does_not_prove_natural_language_chaos": True,
                "does_not_prove_infinite_time_lyapunov_or_srb": True,
            },
        }
        result_path = run_dir / "result.json"
        atomic_json(result_path, result)
        complete = {
            "run_id": config["run_id"],
            "completed_utc": utc_now(),
            "status": "COMPLETE",
            "classification": result["classification"],
            "technical_pass": analysis["technical_pass"],
            "gate_b_pass": analysis["gate_b"]["pass"],
            "gate_c_pass": analysis["gate_c"]["pass"],
            "gate_d_pass": analysis["gate_d"]["pass"],
            "result_sha256": sha256_file(result_path),
            "run_lock_sha256": sha256_file(run_dir / "run_lock.json"),
            "gpu_preflight_sha256": sha256_file(run_dir / "gpu_preflight.json"),
        }
        atomic_json(run_dir / "complete.json", complete)
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "classification": result["classification"],
                    "technical_pass": analysis["technical_pass"],
                    "gate_b_pass": analysis["gate_b"]["pass"],
                    "gate_c_pass": analysis["gate_c"]["pass"],
                    "gate_d_pass": analysis["gate_d"]["pass"],
                    "model_forward": counter["model_forward"],
                },
                indent=2,
            )
        )
        return 0 if analysis["technical_pass"] else 2
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
