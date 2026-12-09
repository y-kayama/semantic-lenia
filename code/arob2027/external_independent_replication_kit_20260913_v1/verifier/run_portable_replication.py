from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any


SOURCE = Path(__file__).resolve()
PACKAGE_ROOT = SOURCE.parents[1]
INPUT_ROOT = PACKAGE_ROOT / "primary_inputs"
CONFIG_PATH = SOURCE.parent / "portable_config.json"
INPUT_MANIFEST = PACKAGE_ROOT / "metadata" / "PRIMARY_INPUTS_SHA256_MANIFEST.csv"
if str(SOURCE.parent) not in sys.path:
    sys.path.insert(0, str(SOURCE.parent))

from decimal_cleanroom_core import (  # noqa: E402
    Interval,
    certify_task,
    exp_interval,
    jsonable,
    source_structure_checks,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_mode_json(path: Path, mode: str) -> Any:
    if mode == "decimal_literal":
        return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if mode == "binary64_exact":
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_float=lambda text: Decimal.from_float(float(text)),
        )
    raise ValueError(f"unknown numeric mode: {mode}")


def parameter_value(literal: str, mode: str) -> Decimal:
    if mode == "decimal_literal":
        return Decimal(literal)
    if mode == "binary64_exact":
        return Decimal.from_float(float(literal))
    raise ValueError(mode)


def verify_primary_inputs() -> dict[str, Any]:
    rows = list(csv.DictReader(INPUT_MANIFEST.read_text(encoding="utf-8-sig").splitlines()))
    missing = []
    size_mismatch = []
    hash_mismatch = []
    for row in rows:
        path = PACKAGE_ROOT / row["relative_path"]
        if not path.is_file():
            missing.append(row["relative_path"])
            continue
        if path.stat().st_size != int(row["size_bytes"]):
            size_mismatch.append(row["relative_path"])
        if sha256_file(path) != row["sha256"].lower():
            hash_mismatch.append(row["relative_path"])
    return {
        "manifest": str(INPUT_MANIFEST.relative_to(PACKAGE_ROOT)).replace("\\", "/"),
        "manifest_sha256": sha256_file(INPUT_MANIFEST),
        "entries": len(rows),
        "missing": missing,
        "size_mismatch": size_mismatch,
        "sha256_mismatch": hash_mismatch,
        "pass": not missing and not size_mismatch and not hash_mismatch,
    }


def run_numeric_mode(mode: str, config: dict[str, Any]) -> dict[str, Any]:
    aa10 = load_mode_json(INPUT_ROOT / "aa10_candidate_result.json", mode)
    aa5 = load_mode_json(INPUT_ROOT / "aa5_global_attractor_result.json", mode)
    aa2 = load_mode_json(INPUT_ROOT / "aa2_fixed_context_run_lock.json", mode)
    v3t = json.loads((INPUT_ROOT / "v3t_parameters_result.json").read_text(encoding="utf-8"))
    parameters = {
        name: parameter_value(literal, mode)
        for name, literal in v3t["parameters_as_decimal_literals"].items()
    }
    eta = aa2["config"]["eta"]
    multiplier = exp_interval(Interval(-eta, eta))

    task_results = {
        task: certify_task(
            row,
            aa10["target_center"],
            multiplier,
            parameters["mu"],
            parameters["sigma"],
            parameters["dt"],
            int(config["maximum_subdivision_depth"]),
            Decimal(config["basis_determinant_abs_minimum"]),
        )
        for task, row in sorted(aa10["task_results"].items())
    }

    expected_tasks = set(config["expected_tasks"])
    aa2_tasks = aa2["inputs"]["model"]["tasks"]
    coupling_match = {
        task: aa10["task_results"][task]["coupling"] == aa2_tasks[task]["final_coupling"]
        for task in sorted(expected_tasks)
    }
    coupling_checks = {}
    for task in sorted(expected_tasks):
        matrix = aa10["task_results"][task]["coupling"]
        nonnegative = all(value >= 0 for row in matrix for value in row)
        row_error = max(abs(sum(row, Decimal(0)) - Decimal(1)) for row in matrix)
        coupling_checks[task] = {
            "nonnegative": nonnegative,
            "row_sum_max_abs_error": row_error,
            "row_stochastic": nonnegative
            and row_error <= Decimal(config["coupling_row_sum_max_abs_error"]),
        }

    field_text = (INPUT_ROOT / "semantic_lenia_autonomous.py").read_text(encoding="utf-8")
    coupled_text = (INPUT_ROOT / "fixed_context_coupled_source.py").read_text(encoding="utf-8")
    source_checks = source_structure_checks(field_text, coupled_text)
    aa5_global = aa5.get("status") == "PASS" and all(
        aa5["theorem"]["exact_real_lift"][key]
        for key in (
            "X_nonempty_compact",
            "T_continuous_on_X",
            "T_maps_X_into_X",
            "A_nonempty_compact",
            "strict_invariance_TA_equals_A",
            "attracts_X_in_one_sided_Hausdorff_semidistance",
        )
    )
    gates = {
        "aa10_candidate_classification": aa10.get("classification")
        == "ROTATED_BOX_SAMPLED_CANDIDATE_FOUND",
        "expected_task_sets_match": set(task_results) == expected_tasks == set(aa2_tasks),
        "aa10_aa2_couplings_match": all(coupling_match.values()),
        "couplings_nonnegative_row_stochastic": all(
            item["row_stochastic"] for item in coupling_checks.values()
        ),
        "all_task_certificates_pass": all(item["pass"] for item in task_results.values()),
        "actual_source_structure_matches_reduction": all(source_checks.values()),
        "aa5_exact_real_global_attractor_gates": aa5_global,
    }
    passed = all(gates.values())
    return {
        "mode": mode,
        "status": "PASS" if passed else "FAIL",
        "gates": gates,
        "coupling_checks": coupling_checks,
        "source_structure_checks": source_checks,
        "task_results": task_results,
        "topological_entropy_lower_bound_nats_per_step": Decimal(2).ln() if passed else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Portable independent replication of the Semantic Lenia AA14/AA15 certificate."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory. The verifier refuses to overwrite an existing path.",
    )
    parser.add_argument("--reviewer-id", default="UNSPECIFIED")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else PACKAGE_ROOT / args.output
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)

    started = time.time()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    getcontext().prec = int(config["decimal_precision_digits"])
    input_verification = verify_primary_inputs()
    run_lock = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer_id": args.reviewer_id,
        "package_root": str(PACKAGE_ROOT),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "program_sha256": sha256_file(SOURCE),
        "core_sha256": sha256_file(SOURCE.parent / "decimal_cleanroom_core.py"),
        "config_sha256": sha256_file(CONFIG_PATH),
        "primary_input_verification": input_verification,
        "sealed_reference_read_by_program": False,
        "gpu_forward": 0,
        "model_forward": 0,
        "network_required": False,
        "third_party_packages_required": False,
    }
    write_json(output / "run_lock.json", run_lock)
    if not input_verification["pass"]:
        result = {
            "status": "FAIL",
            "classification": "PRIMARY_INPUT_INTEGRITY_FAILURE",
            "input_verification": input_verification,
        }
        write_json(output / "result.json", result)
        return 3

    mode_results = {
        mode: run_numeric_mode(mode, config)
        for mode in config["numeric_modes"]
    }
    passed = all(item["status"] == "PASS" for item in mode_results.values())
    result = {
        "status": "PASS" if passed else "FAIL",
        "classification": (
            "PORTABLE_DECIMAL_AND_BINARY64_EXACT_REPLICATION_PASS"
            if passed
            else "PORTABLE_REPLICATION_NOT_CERTIFIED"
        ),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer_id": args.reviewer_id,
        "mode_results": mode_results,
        "claim_boundary": {
            "supported_if_pass": "fixed-context exact-real coupled global attractor has h_top >= ln(2) and contains a compact forward-invariant subsystem factoring onto the one-sided full two-shift",
            "not_supported": [
                "external independence if the reviewer only executes author-supplied code",
                "full-shift conjugacy",
                "SRB measure or positive-volume attraction",
                "infinite-time BF16/FP16/FP32 bit-state chaos",
                "automatic transfer to the original natural-language generation loop",
            ],
        },
        "sealed_reference_read_by_program": False,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "result.json", result)
    write_json(
        output / "complete.json",
        {
            "status": result["status"],
            "classification": result["classification"],
            "result_sha256": sha256_file(output / "result.json"),
        },
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "classification": result["classification"],
                "output": str(output),
                "result_sha256": sha256_file(output / "result.json"),
                "task_minimum_margins": {
                    mode: {
                        task: jsonable(task_result["minimum_certified_leaf_margin"])
                        for task, task_result in mode_result["task_results"].items()
                    }
                    for mode, mode_result in mode_results.items()
                },
            },
            ensure_ascii=False,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

