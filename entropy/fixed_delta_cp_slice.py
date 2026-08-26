"""Audit the qutrit-SRE landscape on the fixed ``delta_CP = 180 deg`` slice.

The free phase-Haar catalogue is treated as input.  This script does not
regenerate that catalogue or use the oscillation data to choose a start.  It
loads every strict interior qutrit maximum family, fixes the CP phase to
180 degrees, and maximizes over the three mixing angles from one start per
family.  The endpoint nearest the angle orbit of catalogue family 12 is the
reported continuation branch.  The three quadrature levels and all
multistart endpoints are retained in the JSON output for auditability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize

from neutrino_magic_check import ORDERINGS, pmns
from phase_averaged_resource_landscape import PhaseTorusAverage


ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOGUE = ROOT / "note_outputs" / "phase_averaged_landscape_catalogue.json"
DEFAULT_OUTPUT = ROOT / "note_outputs" / "fixed_delta_cp_slice.json"

DELTA_FIXED_DEG = 180.0
TARGET_FAMILY_INDEX = 12
DEFAULT_NODES = (61, 81, 101)
ANGLE_BOUNDS = [(0.0, 90.0)] * 3
DERIVATIVE_STEPS_DEG = np.array([0.02, 0.02, 0.02], dtype=float)
RANDOM_SEED = 20260826
RANDOM_DIRECTIONS = 64
RANDOM_RADII_DEG = (0.01, 0.05, 0.20)
GRADIENT_TOLERANCE = 1.0e-5
HESSIAN_TOLERANCE = 0.0
DIRECTION_IMPROVEMENT_TOLERANCE = 2.0e-8


def canonical_angles(point: Iterable[float]) -> np.ndarray:
    """Return a finite three-angle vector in the optimizer chart."""
    values = np.asarray(list(point), dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"expected three finite angles, received {values!r}")
    return values


def fixed_objective(calculator: PhaseTorusAverage) -> Callable[[np.ndarray], float]:
    """Return the qutrit SRE with the CP phase constrained to 180 degrees."""

    def objective(angles_deg: np.ndarray) -> float:
        angles = canonical_angles(angles_deg)
        return calculator.qutrit_sre(np.r_[angles, DELTA_FIXED_DEG])

    return objective


def optimize_from_start(
    objective: Callable[[np.ndarray], float], start: np.ndarray
) -> dict:
    """Maximize one fixed-phase slice from a prescribed family start."""
    start = canonical_angles(start)
    result = minimize(
        lambda angles: -objective(angles),
        start,
        method="L-BFGS-B",
        bounds=ANGLE_BOUNDS,
        options={
            "maxiter": 1000,
            "ftol": 1.0e-14,
            "gtol": 1.0e-9,
            "maxls": 80,
        },
    )
    point = np.asarray(result.x, dtype=float)
    return {
        "start_angles_deg": start.tolist(),
        "point_angles_deg": point.tolist(),
        "point_deg": np.r_[point, DELTA_FIXED_DEG].tolist(),
        "value": float(objective(point)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "max_constraint_violation_deg": float(
            max(0.0, -np.min(point), np.max(point) - 90.0)
        ),
    }


def reflection_orbit(point_angles_deg: np.ndarray) -> list[np.ndarray]:
    """The exact qutrit reflection orbit on the delta=180 section."""
    point = canonical_angles(point_angles_deg)
    partner = np.array([90.0 - point[0], point[1], 90.0 - point[2]])
    return [point, partner]


def angle_distance(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(canonical_angles(first) - canonical_angles(second)))


def orbit_distance(first: np.ndarray, second: np.ndarray) -> float:
    return min(angle_distance(a, second) for a in reflection_orbit(first))


def nearest_orbit_point(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, float]:
    orbit = reflection_orbit(first)
    distances = [angle_distance(point, second) for point in orbit]
    index = int(np.argmin(distances))
    return orbit[index], float(distances[index])


def periodic_segments(interval_deg: Iterable[float]) -> list[tuple[float, float]]:
    lower, upper = map(float, interval_deg)
    if upper <= 360.0:
        return [(lower, upper)]
    return [(lower, 360.0), (0.0, upper - 360.0)]


def periodic_distance(first_deg: float, second_deg: float) -> float:
    return float(abs((float(first_deg) - float(second_deg) + 180.0) % 360.0 - 180.0))


def in_periodic_interval(value_deg: float, interval_deg: Iterable[float]) -> bool:
    value = float(value_deg) % 360.0
    return any(lower <= value <= upper for lower, upper in periodic_segments(interval_deg))


def distance_to_periodic_interval(value_deg: float, interval_deg: Iterable[float]) -> float:
    if in_periodic_interval(value_deg, interval_deg):
        return 0.0
    endpoints = [endpoint for segment in periodic_segments(interval_deg) for endpoint in segment]
    return min(periodic_distance(value_deg, endpoint) for endpoint in endpoints)


def finite_derivatives_3d(
    function: Callable[[np.ndarray], float],
    point: np.ndarray,
    steps_deg: np.ndarray = DERIVATIVE_STEPS_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference gradient and Hessian in the three angles."""
    point = canonical_angles(point)
    steps = np.asarray(steps_deg, dtype=float)
    if steps.shape != (3,) or np.any(steps <= 0.0):
        raise ValueError("three positive derivative steps are required")
    dimension = 3
    basis = np.eye(dimension)
    center = float(function(point))
    gradient = np.empty(dimension, dtype=float)
    hessian = np.empty((dimension, dimension), dtype=float)
    for i in range(dimension):
        hi = steps[i]
        plus = point + hi * basis[i]
        minus = point - hi * basis[i]
        f_plus = float(function(plus))
        f_minus = float(function(minus))
        gradient[i] = (f_plus - f_minus) / (2.0 * hi)
        hessian[i, i] = (f_plus - 2.0 * center + f_minus) / hi**2
        for j in range(i):
            hj = steps[j]
            f_pp = float(function(point + hi * basis[i] + hj * basis[j]))
            f_pm = float(function(point + hi * basis[i] - hj * basis[j]))
            f_mp = float(function(point - hi * basis[i] + hj * basis[j]))
            f_mm = float(function(point - hi * basis[i] - hj * basis[j]))
            hessian[i, j] = hessian[j, i] = (
                f_pp - f_pm - f_mp + f_mm
            ) / (4.0 * hi * hj)
    return gradient, hessian


def random_direction_validation(
    function: Callable[[np.ndarray], float], point: np.ndarray, seed: int
) -> dict:
    """Check random shells around the selected endpoint in three dimensions."""
    point = canonical_angles(point)
    rng = np.random.default_rng(seed)
    center = float(function(point))
    directions = rng.normal(size=(RANDOM_DIRECTIONS, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    checks = []
    for radius in RANDOM_RADII_DEG:
        values = np.asarray(
            [function(point + radius * direction) for direction in directions], dtype=float
        )
        differences = values - center
        checks.append(
            {
                "radius_deg": float(radius),
                "directions": RANDOM_DIRECTIONS,
                "largest_neighbor_minus_center": float(np.max(differences)),
                "smallest_neighbor_minus_center": float(np.min(differences)),
                "all_neighbors_lower": bool(np.max(differences) < 0.0),
                "pass_at_tolerance": bool(
                    np.max(differences) <= DIRECTION_IMPROVEMENT_TOLERANCE
                ),
            }
        )
    return {"seed": int(seed), "checks": checks}


def derivative_record(function: Callable[[np.ndarray], float], point: np.ndarray) -> dict:
    gradient, hessian = finite_derivatives_3d(function, point)
    eigenvalues = np.linalg.eigvalsh(hessian)
    return {
        "finite_difference_steps_deg": DERIVATIVE_STEPS_DEG.tolist(),
        "gradient_per_degree": gradient.tolist(),
        "gradient_norm_per_degree": float(np.linalg.norm(gradient)),
        "hessian_per_degree2": hessian.tolist(),
        "hessian_eigenvalues_per_degree2": eigenvalues.tolist(),
        "negative_definite_hessian": bool(np.max(eigenvalues) < HESSIAN_TOLERANCE),
        "stationary_gradient_pass": bool(np.linalg.norm(gradient) <= GRADIENT_TOLERANCE),
        "hessian_sign_pass": bool(np.max(eigenvalues) < HESSIAN_TOLERANCE),
    }


def strict_qutrit_families(catalogue: dict) -> list[dict]:
    families = [
        family
        for family in catalogue["families"]["qutrit"]
        if family.get("type") == "maximum"
        and family.get("validation", {}).get("strict_validated_interior_extremum") is True
    ]
    families.sort(key=lambda family: int(family["family_index"]))
    return families


def target_family_angle_orbit(family: dict) -> list[np.ndarray]:
    """Read family 12's explicit orbit, keeping unique three-angle points."""
    raw = family.get("orbit_points_deg") or [family["representative_point_deg"]]
    points: list[np.ndarray] = []
    for point in raw:
        candidate = canonical_angles(np.asarray(point, dtype=float)[:3])
        if not any(angle_distance(candidate, existing) < 1.0e-8 for existing in points):
            points.append(candidate)
    return points


def annotate_multistart(
    rows: list[dict], target_orbit: list[np.ndarray]
) -> list[dict]:
    annotated = []
    for row in rows:
        point = np.asarray(row["point_angles_deg"], dtype=float)
        distances = [angle_distance(point, target) for target in target_orbit]
        row = dict(row)
        row["distance_to_target_family12_orbit_deg"] = float(min(distances))
        row["nearest_target_family12_angle_deg"] = target_orbit[int(np.argmin(distances))].tolist()
        annotated.append(row)
    return annotated


def select_branch(rows: list[dict]) -> dict:
    """Select the endpoint nearest family 12, with value as deterministic tie-break."""
    return min(
        rows,
        key=lambda row: (
            float(row["distance_to_target_family12_orbit_deg"]),
            -float(row["value"]),
            int(row["source_family_index"]),
        ),
    )


def convergence_level(
    nodes: int, families: list[dict], target_orbit: list[np.ndarray]
) -> dict:
    calculator = PhaseTorusAverage(int(nodes))
    objective = fixed_objective(calculator)
    rows = []
    for family in families:
        start = np.asarray(family["representative_point_deg"], dtype=float)[:3]
        row = optimize_from_start(objective, start)
        row["source_family_index"] = int(family["family_index"])
        rows.append(row)
    rows = annotate_multistart(rows, target_orbit)
    selected = select_branch(rows)
    return {
        "nodes_per_phase": int(nodes),
        "total_torus_nodes": int(nodes) ** 2,
        "multistart_count": len(rows),
        "multistart_endpoints": rows,
        "selected_branch": {
            "source_family_index": int(selected["source_family_index"]),
            "point_angles_deg": selected["point_angles_deg"],
            "point_deg": selected["point_deg"],
            "value": float(selected["value"]),
            "distance_to_family12_orbit_deg": float(
                selected["distance_to_target_family12_orbit_deg"]
            ),
            "optimizer_success": bool(selected["optimizer_success"]),
            "iterations": int(selected["iterations"]),
            "function_evaluations": int(selected["function_evaluations"]),
        },
    }


def selected_orbit_point_for_reference(
    point: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, float]:
    orbit = reflection_orbit(point)
    distances = [angle_distance(candidate, reference) for candidate in orbit]
    index = int(np.argmin(distances))
    return orbit[index], float(distances[index])


def phase_membership() -> dict:
    output = {}
    for ordering in ("NO", "IO"):
        one_sigma = np.asarray(ORDERINGS[ordering]["one_sigma"][3], dtype=float)
        three_sigma = np.asarray(ORDERINGS[ordering]["three_sigma"][3], dtype=float)
        output[ordering] = {
            "best_fit_deg": float(ORDERINGS[ordering]["delta_deg"]),
            "one_sigma_interval_deg": one_sigma.tolist(),
            "three_sigma_interval_deg": three_sigma.tolist(),
            "fixed_delta_deg": DELTA_FIXED_DEG,
            "inside_one_sigma": in_periodic_interval(DELTA_FIXED_DEG, one_sigma),
            "inside_three_sigma": in_periodic_interval(DELTA_FIXED_DEG, three_sigma),
            "distance_to_one_sigma_interval_deg": distance_to_periodic_interval(
                DELTA_FIXED_DEG, one_sigma
            ),
            "distance_to_three_sigma_interval_deg": distance_to_periodic_interval(
                DELTA_FIXED_DEG, three_sigma
            ),
        }
    return output


def run(
    catalogue_path: Path = DEFAULT_CATALOGUE,
    output_path: Path = DEFAULT_OUTPUT,
    nodes: Iterable[int] = DEFAULT_NODES,
) -> dict:
    catalogue_bytes = catalogue_path.read_bytes()
    catalogue = json.loads(catalogue_bytes.decode("utf-8"))
    catalogue_hash = hashlib.sha256(catalogue_bytes).hexdigest().upper()
    families = strict_qutrit_families(catalogue)
    if len(families) != 23:
        raise RuntimeError(
            "The fixed-phase audit expects 23 strict interior qutrit families; "
            f"found {len(families)}"
        )
    target_candidates = [
        family for family in families if int(family["family_index"]) == TARGET_FAMILY_INDEX
    ]
    if len(target_candidates) != 1:
        raise RuntimeError("catalogue family 12 is not a unique strict qutrit maximum")
    target_family = target_candidates[0]
    target_orbit = target_family_angle_orbit(target_family)
    if len(target_orbit) != 2:
        raise RuntimeError(
            "family 12 should have two distinct three-angle representatives on the "
            f"fixed phase slice, found {len(target_orbit)}"
        )

    node_list = sorted({int(value) for value in nodes})
    if node_list != list(DEFAULT_NODES):
        raise ValueError(f"production convergence requires exactly {list(DEFAULT_NODES)}")
    convergence = [convergence_level(level, families, target_orbit) for level in node_list]
    finest = convergence[-1]["selected_branch"]
    finest_angles = np.asarray(finest["point_angles_deg"], dtype=float)
    finest_calculator = PhaseTorusAverage(node_list[-1])
    finest_objective = fixed_objective(finest_calculator)
    finest_value = float(finest_objective(finest_angles))
    reflected_orbit = reflection_orbit(finest_angles)
    reflected_values = [float(finest_objective(point)) for point in reflected_orbit]

    for level in convergence:
        selected = level["selected_branch"]
        point = np.asarray(selected["point_angles_deg"], dtype=float)
        selected["coordinate_drift_from_finest_deg"] = float(
            min(angle_distance(point, finest_angles), orbit_distance(point, finest_angles))
        )
        selected["value_difference_from_finest"] = float(selected["value"] - finest_value)

    no_reference = np.asarray(ORDERINGS["NO"]["exp_deg"], dtype=float)
    io_reference = np.asarray(ORDERINGS["IO"]["exp_deg"], dtype=float)
    reference_distances = {}
    for ordering, reference in (("NO", no_reference), ("IO", io_reference)):
        nearest, distance = selected_orbit_point_for_reference(finest_angles, reference)
        reference_distances[ordering] = {
            "reference_angles_deg": reference.tolist(),
            "nearest_reflection_orbit_point_deg": nearest.tolist(),
            "d3_deg": distance,
        }

    derivative = derivative_record(finest_objective, finest_angles)
    random_validation = random_direction_validation(
        finest_objective, finest_angles, seed=RANDOM_SEED
    )
    pmns_matrix = pmns(np.deg2rad(finest_angles), DELTA_FIXED_DEG)
    unitarity = pmns_matrix.conj().T @ pmns_matrix - np.eye(3)

    result = {
        "schema_version": 1,
        "description": (
            "Fixed-delta_CP=180 degree qutrit-SRE slice audit. The free phase-Haar "
            "catalogue is an input; no catalogue regeneration or phase-based branch "
            "selection is performed."
        ),
        "catalogue": {
            "path": str(catalogue_path.relative_to(ROOT)),
            "sha256": catalogue_hash,
            "schema_version": catalogue.get("schema_version"),
        },
        "scope": {
            "functional": "complete 12-state qutrit stabilizer Renyi-2 entropy averaged over independent phase torus",
            "fixed_delta_cp_deg": DELTA_FIXED_DEG,
            "optimized_coordinates": ["theta12_deg", "theta13_deg", "theta23_deg"],
            "angle_bounds_deg": [[0.0, 90.0]] * 3,
            "strict_qutrit_family_count": len(families),
            "start_rule": "one representative point per strict interior qutrit maximum family; delta_CP replaced by 180 degrees",
            "branch_rule": "among all multistart endpoints, select the endpoint with minimum Euclidean three-angle distance to the explicit family-12 angle orbit; value and source index are deterministic tie-breaks",
            "target_family_index": TARGET_FAMILY_INDEX,
            "target_family_angle_orbit_deg": [point.tolist() for point in target_orbit],
            "optimizer": "bounded L-BFGS-B maximizing qutrit_sre",
        },
        "quadrature": {
            "levels_nodes_per_phase": node_list,
            "total_torus_nodes": [level**2 for level in node_list],
            "average": "uniform tensor-product periodic trapezoidal rule over independent phi21 and phi31",
        },
        "convergence": convergence,
        "selected_branch": {
            "source_family_index_at_finest": int(finest["source_family_index"]),
            "point_angles_deg": finest_angles.tolist(),
            "point_deg": np.r_[finest_angles, DELTA_FIXED_DEG].tolist(),
            "value": finest_value,
            "reflection_orbit_deg": [
                np.r_[point, DELTA_FIXED_DEG].tolist() for point in reflected_orbit
            ],
            "reflection_orbit_values": reflected_values,
            "reflection_orbit_value_residual": float(np.ptp(reflected_values)),
            "distance_to_family12_orbit_deg": float(
                finest["distance_to_family12_orbit_deg"]
            ),
            "local_derivatives_3d": derivative,
            "random_direction_validation_3d": random_validation,
        },
        "nufit_comparison": {
            "source": "NuFIT 6.1 IC24 with SK atmospheric data",
            "three_angle_distances_to_selected_reflection_orbit": reference_distances,
            "phase_interval_membership": phase_membership(),
        },
        "checks": {
            "pmns_unitarity_max_abs_residual": float(np.max(np.abs(unitarity))),
            "optimizer_success_all_levels": all(
                endpoint["optimizer_success"]
                for level in convergence
                for endpoint in level["multistart_endpoints"]
            ),
            "selected_gradient_pass": bool(derivative["stationary_gradient_pass"]),
            "selected_hessian_sign_pass": bool(derivative["hessian_sign_pass"]),
            "selected_random_direction_pass": all(
                check["pass_at_tolerance"]
                for check in random_validation["checks"]
            ),
        },
        "interpretation": (
            "This is a maximum of the explicitly specified three-dimensional "
            "CP-conserving slice. It is an independent fixed-phase comparison, "
            "not a second estimate of delta_CP from the unconstrained four-dimensional "
            "landscape."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--nodes",
        nargs="+",
        type=int,
        default=list(DEFAULT_NODES),
        help="Production phase quadrature levels; must be 61 81 101",
    )
    args = parser.parse_args()
    result = run(args.catalogue, args.output, args.nodes)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
