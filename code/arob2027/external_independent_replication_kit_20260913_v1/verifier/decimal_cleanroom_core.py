from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any


SOURCE = Path(__file__).resolve()
BRIDGE_ROOT = SOURCE.parents[1]
V3AA_ROOT = SOURCE.parents[2]
PROJECT_ROOT = SOURCE.parents[3]
PROTOCOL = BRIDGE_ROOT / "protocol" / "V3AA14_DECIMAL_CLEANROOM_INDEPENDENT_REPLICATION_PREREG_20260913_JA.md"
AMENDMENT = BRIDGE_ROOT / "protocol" / "V3AA14_TECHNICAL_AMENDMENT_20260913_JA.md"
CONFIG = BRIDGE_ROOT / "protocol" / "v3aa14_decimal_cleanroom_config_r2.json"
AA10_RESULT = BRIDGE_ROOT / "runs" / "SL8B-AV3AA10-ROTATED-BOX-BOUNDARY-SCREEN-20260913-001" / "result.json"
AA5_RESULT = BRIDGE_ROOT / "runs" / "SL8B-AV3AA5-FIXED-CONTEXT-ATTRACTOR-THEOREM-AUDIT-20260913-001" / "result.json"
AA2_LOCK = V3AA_ROOT / "runs" / "SL8B-AV3AA2-FIXED-CONTEXT-LATENT-LOOP-CONFIRM-20260913-001" / "run_lock.json"
V3T_RESULT = PROJECT_ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json"
COUPLED_SOURCE = V3AA_ROOT / "src" / "run_v3aa_fixed_context_latent_loop_confirmation.py"
FIELD_SOURCE = PROJECT_ROOT / "implementation" / "autonomous_v3" / "semantic_lenia_autonomous.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_decimal_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def package_fingerprint() -> str:
    rows = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name") or "UNKNOWN"
        rows.append((name.lower(), distribution.version))
    return hashlib.sha256(json.dumps(sorted(rows), ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Interval:
    lo: Decimal
    hi: Decimal

    def __post_init__(self) -> None:
        if self.lo.is_nan() or self.hi.is_nan() or self.lo > self.hi:
            raise ValueError(f"invalid interval [{self.lo}, {self.hi}]")


def point(value: Decimal | int | str) -> Interval:
    decimal = value if isinstance(value, Decimal) else Decimal(value)
    return Interval(decimal, decimal)


def add(left: Interval, right: Interval) -> Interval:
    return Interval((left.lo + right.lo).next_minus(), (left.hi + right.hi).next_plus())


def neg(value: Interval) -> Interval:
    return Interval(-value.hi, -value.lo)


def sub(left: Interval, right: Interval) -> Interval:
    return add(left, neg(right))


def mul(left: Interval, right: Interval) -> Interval:
    products = (
        left.lo * right.lo,
        left.lo * right.hi,
        left.hi * right.lo,
        left.hi * right.hi,
    )
    return Interval(min(products).next_minus(), max(products).next_plus())


def div(left: Interval, right: Interval) -> Interval:
    if right.lo <= 0 <= right.hi:
        raise ZeroDivisionError("interval denominator contains zero")
    if right.lo > 0:
        reciprocal = Interval((Decimal(1) / right.hi).next_minus(), (Decimal(1) / right.lo).next_plus())
    else:
        reciprocal = Interval((Decimal(1) / right.lo).next_minus(), (Decimal(1) / right.hi).next_plus())
    return mul(left, reciprocal)


def exp_interval(value: Interval) -> Interval:
    # Decimal.exp is correctly rounded; one Decimal ulp is added on both sides.
    return Interval(value.lo.exp().next_minus(), value.hi.exp().next_plus())


def sum_intervals(values: list[Interval]) -> Interval:
    total = point(0)
    for value in values:
        total = add(total, value)
    return total


def affine(coefficients: list[Decimal], variables: list[Interval], offset: Decimal = Decimal(0)) -> Interval:
    return add(point(offset), sum_intervals([mul(point(coefficient), variable) for coefficient, variable in zip(coefficients, variables)]))


def growth_at_point(value: Decimal, mu: Decimal, sigma: Decimal) -> Interval:
    z = div(sub(point(value), point(mu)), point(sigma))
    exponent = mul(point(Decimal("-0.5")), mul(z, z))
    return sub(mul(point(2), exp_interval(exponent)), point(1))


def growth_interval(value: Interval, mu: Decimal, sigma: Decimal) -> Interval:
    left = growth_at_point(value.lo, mu, sigma)
    right = growth_at_point(value.hi, mu, sigma)
    lower = min(left.lo, right.lo).next_minus()
    upper = Decimal(1) if value.lo <= mu <= value.hi else max(left.hi, right.hi).next_plus()
    return Interval(lower, upper)


def determinant_interval(matrix: list[list[Decimal]]) -> Interval:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    positive = add(add(mul(point(a), mul(point(e), point(i))), mul(point(b), mul(point(f), point(g)))), mul(point(c), mul(point(d), point(h))))
    negative = add(add(mul(point(c), mul(point(e), point(g))), mul(point(b), mul(point(d), point(i)))), mul(point(a), mul(point(f), point(h))))
    return sub(positive, negative)


def gram_matrix(basis: list[list[Decimal]]) -> list[list[Interval]]:
    return [
        [sum_intervals([mul(point(basis[channel][j]), point(basis[channel][k])) for channel in range(3)]) for k in range(3)]
        for j in range(3)
    ]


def center_offsets(basis: list[list[Decimal]], center_scalar: Decimal, target: list[Decimal]) -> list[Interval]:
    return [
        sum_intervals([mul(point(basis[channel][axis]), point(center_scalar - target[channel])) for channel in range(3)])
        for axis in range(3)
    ]


def evaluate_cell(
    coordinates: list[Interval],
    axis: int,
    side: str,
    orientation: int,
    target_halfwidth: Decimal,
    center_scalar: Decimal,
    basis: list[list[Decimal]],
    gram: list[list[Interval]],
    offsets: list[Interval],
    coupling: list[list[Decimal]],
    multiplier: Interval,
    mu: Decimal,
    sigma: Decimal,
    dt: Decimal,
) -> tuple[Decimal, bool, Interval, list[Interval]]:
    physical = [affine(basis[channel], coordinates, center_scalar) for channel in range(3)]
    potential = [affine(coupling[channel], physical) for channel in range(3)]
    force = [mul(multiplier, growth_interval(value, mu, sigma)) for value in potential]
    updated = [add(physical[channel], mul(point(dt), force[channel])) for channel in range(3)]
    clip_inactive = all(value.lo > 0 and value.hi < 1 for value in updated)

    projected = offsets[axis]
    for k in range(3):
        projected = add(projected, mul(gram[axis][k], coordinates[k]))
    projected_force = sum_intervals([mul(point(basis[channel][axis]), force[channel]) for channel in range(3)])
    projected = add(projected, mul(point(dt), projected_force))

    if orientation > 0:
        margin = -target_halfwidth - projected.hi if side == "lower" else projected.lo - target_halfwidth
    else:
        margin = projected.lo - target_halfwidth if side == "lower" else -target_halfwidth - projected.hi
    return margin, clip_inactive, projected, updated


def certify_face(
    axis: int,
    side: str,
    side_value: Decimal,
    halfwidth: list[Decimal],
    orientation: int,
    target_halfwidth: Decimal,
    center_scalar: Decimal,
    basis: list[list[Decimal]],
    gram: list[list[Interval]],
    offsets: list[Interval],
    coupling: list[list[Decimal]],
    multiplier: Interval,
    mu: Decimal,
    sigma: Decimal,
    dt: Decimal,
    maximum_depth: int,
) -> dict[str, Any]:
    free_axes = [index for index in range(3) if index != axis]
    initial = [Interval(-value, value) for value in halfwidth]
    initial[axis] = point(side_value)
    stack: list[tuple[list[Interval], int]] = [(initial, 0)]
    visited = 0
    accepted = 0
    max_depth_reached = 0
    minimum_margin: Decimal | None = None
    failure: dict[str, Any] | None = None

    while stack:
        coordinates, depth = stack.pop()
        visited += 1
        max_depth_reached = max(max_depth_reached, depth)
        margin, clip_inactive, projected, updated = evaluate_cell(
            coordinates,
            axis,
            side,
            orientation,
            target_halfwidth,
            center_scalar,
            basis,
            gram,
            offsets,
            coupling,
            multiplier,
            mu,
            sigma,
            dt,
        )
        if margin > 0 and clip_inactive:
            accepted += 1
            minimum_margin = margin if minimum_margin is None else min(minimum_margin, margin)
            continue
        if depth >= maximum_depth:
            failure = {
                "depth": depth,
                "margin": margin,
                "clip_inactive": clip_inactive,
                "projected": [projected.lo, projected.hi],
                "updated": [[value.lo, value.hi] for value in updated],
                "coordinates": [[value.lo, value.hi] for value in coordinates],
            }
            break

        split_axis = max(
            free_axes,
            key=lambda index: (coordinates[index].hi - coordinates[index].lo) / halfwidth[index],
        )
        current = coordinates[split_axis]
        middle = (current.lo + current.hi) / Decimal(2)
        left = list(coordinates)
        right = list(coordinates)
        left[split_axis] = Interval(current.lo, middle)
        right[split_axis] = Interval(middle, current.hi)
        stack.append((right, depth + 1))
        stack.append((left, depth + 1))

    passed = failure is None
    return {
        "pass": passed,
        "visited_cells": visited,
        "certified_leaf_cells": accepted,
        "maximum_depth_reached": max_depth_reached,
        "minimum_certified_leaf_margin": minimum_margin if passed else None,
        "failed_leaf": failure,
    }


def certify_task(
    row: dict[str, Any],
    target_center: list[Decimal],
    multiplier: Interval,
    mu: Decimal,
    sigma: Decimal,
    dt: Decimal,
    maximum_depth: int,
    determinant_minimum: Decimal,
) -> dict[str, Any]:
    basis = row["basis_columns"]
    coupling = row["coupling"]
    pair = row["best_pair"]
    target_halfwidth = pair["target_halfwidth"]
    gram = gram_matrix(basis)
    determinant = determinant_interval(basis)

    target_coordinates = [Interval(-value, value) for value in target_halfwidth]
    target_physical = [affine(basis[channel], target_coordinates, target_center[channel]) for channel in range(3)]
    target_inside = all(value.lo > 0 and value.hi < 1 for value in target_physical)
    determinant_large = determinant.lo > determinant_minimum or determinant.hi < -determinant_minimum

    branch_results: dict[str, Any] = {}
    branch_axis0: dict[str, Interval] = {}
    all_contained = True
    all_domains_inside = True
    all_faces = True
    task_minimum: Decimal | None = None
    total_visited = 0

    for branch in ("I0", "I1"):
        candidate = pair[branch]
        center_scalar = candidate["center_scalar"]
        halfwidth = candidate["halfwidth"]
        orientation = [int(value) for value in candidate["orientation"]]
        full_coordinates = [Interval(-value, value) for value in halfwidth]
        physical_domain = [affine(basis[channel], full_coordinates, center_scalar) for channel in range(3)]
        domain_inside = all(value.lo > 0 and value.hi < 1 for value in physical_domain)
        offsets = center_offsets(basis, center_scalar, target_center)
        target_projection = []
        for axis in range(3):
            coordinate = offsets[axis]
            for k in range(3):
                coordinate = add(coordinate, mul(gram[axis][k], full_coordinates[k]))
            target_projection.append(coordinate)
        contained = all(
            target_projection[axis].lo >= -target_halfwidth[axis]
            and target_projection[axis].hi <= target_halfwidth[axis]
            for axis in range(3)
        )
        branch_axis0[branch] = target_projection[0]
        all_contained = all_contained and contained
        all_domains_inside = all_domains_inside and domain_inside

        faces: dict[str, Any] = {}
        branch_pass = True
        branch_minimum: Decimal | None = None
        for axis in range(3):
            axis_faces = {}
            for side, side_value in (("lower", -halfwidth[axis]), ("upper", halfwidth[axis])):
                face = certify_face(
                    axis,
                    side,
                    side_value,
                    halfwidth,
                    orientation[axis],
                    target_halfwidth[axis],
                    center_scalar,
                    basis,
                    gram,
                    offsets,
                    coupling,
                    multiplier,
                    mu,
                    sigma,
                    dt,
                    maximum_depth,
                )
                axis_faces[side] = face
                total_visited += face["visited_cells"]
                branch_pass = branch_pass and face["pass"]
                if face["pass"]:
                    margin = face["minimum_certified_leaf_margin"]
                    branch_minimum = margin if branch_minimum is None else min(branch_minimum, margin)
            faces[str(axis)] = axis_faces
        all_faces = all_faces and branch_pass
        if branch_pass:
            task_minimum = branch_minimum if task_minimum is None else min(task_minimum, branch_minimum)
        branch_results[branch] = {
            "pass": branch_pass,
            "center_scalar": center_scalar,
            "halfwidth": halfwidth,
            "orientation": orientation,
            "domain_inside_open_cube": domain_inside,
            "contained_in_target": contained,
            "target_coordinate_intervals": [[value.lo, value.hi] for value in target_projection],
            "minimum_certified_leaf_margin": branch_minimum if branch_pass else None,
            "faces": faces,
        }

    separated = branch_axis0["I0"].hi < branch_axis0["I1"].lo
    separation_gap = branch_axis0["I1"].lo - branch_axis0["I0"].hi
    structural_gates = {
        "basis_determinant_interval_excludes_abs_le_threshold": determinant_large,
        "target_inside_open_field_cube": target_inside,
        "both_domains_inside_open_field_cube": all_domains_inside,
        "both_domains_contained_in_target": all_contained,
        "branch_boxes_strictly_separated": separated,
        "all_faces_decimal_interval_certified": all_faces,
    }
    return {
        "pass": all(structural_gates.values()),
        "basis_determinant_interval": [determinant.lo, determinant.hi],
        "target_physical_intervals": [[value.lo, value.hi] for value in target_physical],
        "branch_axis0_target_coordinate_intervals": {
            name: [value.lo, value.hi] for name, value in branch_axis0.items()
        },
        "branch_separation_gap": separation_gap,
        "minimum_certified_leaf_margin": task_minimum if all_faces else None,
        "total_visited_cells": total_visited,
        "structural_gates": structural_gates,
        "branches": branch_results,
    }


def function_nodes(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [item for item in ast.walk(node) if isinstance(item, ast.Call) and dotted_name(item.func) == name]


def has_constant(node: ast.AST, value: Any) -> bool:
    return any(isinstance(item, ast.Constant) and item.value == value for item in ast.walk(node))


def source_structure_checks(field_text: str, coupled_text: str) -> dict[str, bool]:
    field_tree = ast.parse(field_text)
    coupled_tree = ast.parse(coupled_text)
    field_functions = function_nodes(field_tree)
    coupled_functions = function_nodes(coupled_tree)

    ring = field_functions.get("ring_kernel")
    potential = field_functions.get("potential")
    step = field_functions.get("step")
    fixed = coupled_functions.get("fixed_forward")
    expected = coupled_functions.get("expected_embedding")
    paired = coupled_functions.get("run_fc_pair")

    normalized_kernel = bool(
        ring
        and any(
            isinstance(item, ast.Return)
            and isinstance(item.value, ast.BinOp)
            and isinstance(item.value.op, ast.Div)
            and isinstance(item.value.left, ast.Name)
            and item.value.left.id == "kernel"
            and isinstance(item.value.right, ast.Name)
            and item.value.right.id == "total"
            for item in ast.walk(ring)
        )
    )
    spatial_coupling = bool(
        potential
        and calls(potential, "np.einsum")
        and has_constant(potential, "cd,dxy->cxy")
    )
    field_clip = bool(step and calls(step, "np.clip") and has_constant(step, 0.0) and has_constant(step, 1.0))
    fixed_keywords = False
    if fixed:
        for call in ast.walk(fixed):
            if not isinstance(call, ast.Call):
                continue
            keyword_values = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
            if (
                isinstance(keyword_values.get("past_key_values"), ast.Constant)
                and keyword_values["past_key_values"].value is None
                and isinstance(keyword_values.get("use_cache"), ast.Constant)
                and keyword_values["use_cache"].value is False
            ):
                fixed_keywords = True
                break
    fixed_softmax = bool(fixed and calls(fixed, "torch.softmax") and calls(fixed, "expected_embedding"))
    convex_embedding = bool(expected and any(isinstance(item, ast.MatMult) for item in ast.walk(expected)))
    bounded_feedback = bool(paired and calls(paired, "np.tanh") and calls(paired, "np.exp"))
    coupled_clip = bool(paired and calls(paired, "np.clip") and has_constant(paired, 0.0) and has_constant(paired, 1.0))
    channel_broadcast = bool(paired and "multiplier[:, None, None] * force" in ast.unparse(paired))
    return {
        "normalized_spatial_kernel_ast": normalized_kernel,
        "spatially_constant_linear_channel_coupling_ast": spatial_coupling,
        "field_step_clips_to_unit_cube_ast": field_clip,
        "fixed_forward_explicit_no_cache_ast": fixed_keywords,
        "fixed_forward_softmax_then_expected_embedding_ast": fixed_softmax,
        "expected_embedding_uses_probability_weighted_matrix_product_ast": convex_embedding,
        "feedback_uses_tanh_then_exp_ast": bounded_feedback,
        "coupled_field_update_clips_to_unit_cube_ast": coupled_clip,
        "feedback_multiplier_has_channel_broadcast_ast": channel_broadcast,
    }


def main() -> int:
    started = time.time()
    config = load_decimal_json(CONFIG)
    getcontext().prec = int(config["decimal_precision_digits"])
    run_id = config["run_id"]
    output = BRIDGE_ROOT / "runs" / run_id
    if output.exists():
        raise FileExistsError(f"immutable run path exists: {output}")
    output.mkdir(parents=True)

    before_packages = package_fingerprint()
    input_paths = {
        "protocol": PROTOCOL,
        "technical_amendment": AMENDMENT,
        "config": CONFIG,
        "source": SOURCE,
        "aa10_result": AA10_RESULT,
        "aa5_result": AA5_RESULT,
        "aa2_run_lock": AA2_LOCK,
        "v3t_result": V3T_RESULT,
        "coupled_source": COUPLED_SOURCE,
        "field_source": FIELD_SOURCE,
    }
    inputs = {name: {"path": path, "sha256": sha256_file(path)} for name, path in input_paths.items()}
    safety = {
        "gpu_forward": 0,
        "model_forward": 0,
        "network": 0,
        "model_download": 0,
        "package_change": 0,
        "paid_cost_jpy": 0,
    }
    write_json(
        output / "run_lock.json",
        {
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "independence": {
                "imports_aa11_aa12_aa13_modules": False,
                "reads_aa11_aa12_aa13_results": False,
                "uses_numpy_interval_primitives": False,
                "decimal_precision_digits": config["decimal_precision_digits"],
            },
            "package_fingerprint_before": before_packages,
            "safety": safety,
        },
    )

    aa10 = load_decimal_json(AA10_RESULT)
    aa5 = load_decimal_json(AA5_RESULT)
    aa2 = load_decimal_json(AA2_LOCK)
    v3t = load_decimal_json(V3T_RESULT)
    parameters = {name: Decimal(value) for name, value in v3t["parameters_as_decimal_literals"].items()}
    eta = Decimal(config["feedback_eta"])
    multiplier = exp_interval(Interval(-eta, eta))
    target_center = aa10["target_center"]

    task_results = {
        task: certify_task(
            row,
            target_center,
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
    task_sets_match = set(task_results) == expected_tasks == set(aa2_tasks)
    coupling_literal_match = {
        task: aa10["task_results"][task]["coupling"] == aa2_tasks[task]["final_coupling"]
        for task in sorted(expected_tasks)
    }
    coupling_checks = {}
    for task in sorted(expected_tasks):
        matrix = aa10["task_results"][task]["coupling"]
        nonnegative = all(value >= 0 for row in matrix for value in row)
        row_errors = [abs(sum(row, Decimal(0)) - Decimal(1)) for row in matrix]
        maximum_error = max(row_errors)
        coupling_checks[task] = {
            "nonnegative": nonnegative,
            "row_sum_max_abs_error": maximum_error,
            "row_stochastic": nonnegative
            and maximum_error <= Decimal(config["coupling_row_sum_max_abs_error"]),
        }

    source_checks = source_structure_checks(
        FIELD_SOURCE.read_text(encoding="utf-8"),
        COUPLED_SOURCE.read_text(encoding="utf-8"),
    )
    aa5_exact_real = aa5.get("status") == "PASS" and all(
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
    input_hashes_unchanged = all(sha256_file(row["path"]) == row["sha256"] for row in inputs.values())
    own_tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imported_modules = []
    for node in ast.walk(own_tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported_modules.append(node.module or "")
    forbidden_modules = ("run_v3aa11", "run_v3aa12", "run_v3aa13")
    independence_scan = {
        "ast_imports_exclude_aa11_aa12_aa13_modules": not any(
            module.startswith(forbidden) for module in imported_modules for forbidden in forbidden_modules
        ),
        "input_set_excludes_aa11_aa12_aa13_results": all(
            name not in inputs for name in ("aa11_result", "aa12_result", "aa13_result")
        ),
        "numpy_not_imported": "numpy" not in imported_modules,
    }

    theorem_gates = {
        "aa10_candidate_classification": aa10.get("classification") == "ROTATED_BOX_SAMPLED_CANDIDATE_FOUND",
        "expected_task_sets_match": task_sets_match,
        "aa10_aa2_coupling_literals_match": all(coupling_literal_match.values()),
        "couplings_nonnegative_row_stochastic": all(row["row_stochastic"] for row in coupling_checks.values()),
        "all_decimal_interval_task_certificates_pass": all(row["pass"] for row in task_results.values()),
        "actual_source_structure_matches_reduction": all(source_checks.values()),
        "aa5_exact_real_global_attractor_gates": aa5_exact_real,
        "aa2_eta_matches_preregistered_feedback_bound": aa2["config"]["eta"] == eta,
        "cleanroom_independence_scan_pass": all(independence_scan.values()),
        "all_inputs_unchanged": input_hashes_unchanged,
    }
    passed = all(theorem_gates.values())
    classification = (
        "INDEPENDENT_DECIMAL_COUPLED_ATTRACTOR_POSITIVE_ENTROPY_REPLICATED"
        if passed
        else "INDEPENDENT_DECIMAL_COUPLED_ATTRACTOR_POSITIVE_ENTROPY_NOT_REPLICATED"
    )
    entropy_lower_bound = Decimal(2).ln() if passed else None
    after_packages = package_fingerprint()
    result = {
        "run_id": run_id,
        "status": "PASS" if passed else "FAIL",
        "classification": classification,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "implementation": "clean-room Python standard-library Decimal interval arithmetic",
            "decimal_precision_digits": config["decimal_precision_digits"],
            "outward_rounding": "next_minus/next_plus after every arithmetic or transcendental endpoint operation",
            "adaptive_binary_subdivision": True,
            "maximum_depth": config["maximum_subdivision_depth"],
            "feedback_multiplier_interval": [multiplier.lo, multiplier.hi],
            "aa12_aa13_results_read_during_decision": False,
        },
        "theorem_gates": theorem_gates,
        "independence_scan": independence_scan,
        "source_structure_checks": source_checks,
        "coupling_literal_match": coupling_literal_match,
        "coupling_checks": coupling_checks,
        "task_results": task_results,
        "theorem_result_if_pass": {
            "exact_real_fixed_context_coupled_global_attractor": passed,
            "one_sided_full_two_shift_is_continuous_factor_of_compact_forward_invariant_subset": passed,
            "topological_entropy_lower_bound_nats_per_step": entropy_lower_bound,
        },
        "comparison_to_aa12_aa13": "Not performed inside this preregistered decision run; comparison is permitted only after result.json is finalized.",
        "claim_boundary": {
            "replicated_if_pass": "independent Decimal interval replication of the uniform two-branch covering certificate and its exact-real fixed-context global-attractor positive-entropy theorem gates",
            "not_proved": [
                "full-shift conjugacy",
                "positive-volume attraction of the symbolic subsystem",
                "transitivity, mixing, Devaney chaos, ergodicity, or SRB for the whole attractor",
                "infinite-time continuous chaos of the BF16 bit-state map",
                "automatic transfer to the original public natural-language generation loop",
                "external third-party replication",
            ],
        },
        "inputs": inputs,
        "environment": {
            "python": platform.python_version(),
            "decimal_context_precision": getcontext().prec,
        },
        "package_fingerprint_before": before_packages,
        "package_fingerprint_after": after_packages,
        "package_fingerprint_unchanged": before_packages == after_packages,
        "safety": safety,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "result.json", result)
    write_json(
        output / "complete.json",
        {
            "run_id": run_id,
            "status": result["status"],
            "classification": classification,
            "result_sha256": sha256_file(output / "result.json"),
        },
    )
    print(
        json.dumps(
            jsonable(
                {
                    "run_id": run_id,
                    "status": result["status"],
                    "classification": classification,
                    "task_pass": {task: row["pass"] for task, row in task_results.items()},
                    "task_minimum_margins": {
                        task: row["minimum_certified_leaf_margin"] for task, row in task_results.items()
                    },
                    "visited_cells": {task: row["total_visited_cells"] for task, row in task_results.items()},
                    "theorem_gates": theorem_gates,
                }
            ),
            ensure_ascii=False,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
