"""Global multistart catalogue for the phase-Haar resource landscapes.

This companion analysis deliberately does not use a NuFIT point to choose a
headline.  It discovers extrema from deterministic Sobol starts in the full
four-dimensional PMNS chart, refines the discovered basins on a denser phase
torus, and then reports the exact coordinate symmetries that identify repeated
representatives.  A catalogue is evidence for repeatedly found local extrema,
not an analytic completeness proof.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutrino_magic_check import ORDERINGS, pmns  # noqa: E402
from phase_averaged_resource_landscape import (  # noqa: E402
    DERIVATIVE_STEPS_DEG,
    FULL_BOUNDS,
    PhaseTorusAverage,
    canonical_point,
    finite_derivatives,
    periodic_distance,
)


DEFAULT_JSON = ROOT / "note_outputs" / "phase_averaged_landscape_catalogue.json"
DEFAULT_REPORT = ROOT.parent / "GPD" / "analysis" / "phase-averaged-landscape-catalogue.md"

DISCOVERY_N = 21
REFINEMENT_N = 61
SOBOL_POWER = 8  # 2**8 = 256 independent deterministic starts
SEED = 20260826
DISCOVERY_CLUSTER_RADIUS_DEG = 1.25
DISCOVERY_CLUSTER_VALUE = 3.0e-4
REFINED_CLUSTER_RADIUS_DEG = 0.20
REFINED_CLUSTER_VALUE = 2.0e-7
BOUNDARY_TOLERANCE_DEG = 2.0e-4
MAX_REFINEMENT_SEEDS_PER_DISCOVERY_CLUSTER = 2
LOCAL_CHECK_SCALES_DEG = (0.05, 0.20)
LOCAL_CHECK_DIRECTIONS = 20


def torus_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Euclidean distance with the CP phase treated as periodic."""
    first = canonical_point(first)
    second = canonical_point(second)
    difference = first - second
    difference[3] = periodic_distance(first[3], second[3])
    return float(np.linalg.norm(difference))


def orbit_points(kind: str, point: np.ndarray) -> list[np.ndarray]:
    """Return the tested exact PMNS-coordinate symmetry orbit.

    For the qutrit objective the verified generators are complex conjugation
    and the simultaneous complement of theta12 and theta23.  For the encoded
    probability functional, the complete row and column permutation orbit of
    the PMNS matrix is used, together with complex conjugation.  The latter can
    contain up to 72 standard-chart representatives.
    """
    theta12, theta13, theta23, delta = canonical_point(point)
    raw: list[np.ndarray] = []
    if kind == "qutrit":
        for conjugate in (False, True):
            for complement in (False, True):
                raw.append(
                    canonical_point(
                        np.array(
                            [
                                90.0 - theta12 if complement else theta12,
                                theta13,
                                90.0 - theta23 if complement else theta23,
                                -delta if conjugate else delta,
                            ]
                        )
                    )
                )
    elif kind == "nonlocal":
        mixing = pmns(np.deg2rad([theta12, theta13, theta23]), delta)
        permutations = list(itertools.permutations(range(3)))
        for conjugate in (False, True):
            source = mixing.conj() if conjugate else mixing
            for row_permutation in permutations:
                for column_permutation in permutations:
                    permuted = source[np.ix_(row_permutation, column_permutation)]
                    raw.append(pmns_chart_coordinates(permuted))
    else:
        raise ValueError(f"unknown objective kind: {kind}")

    unique: list[np.ndarray] = []
    for candidate in raw:
        if not any(torus_distance(candidate, existing) < 1.0e-8 for existing in unique):
            unique.append(candidate)
    return unique


def pmns_chart_coordinates(mixing: np.ndarray) -> np.ndarray:
    """Extract standard-chart PMNS coordinates from rephasing invariants."""
    mixing = np.asarray(mixing, dtype=complex)
    sine13 = float(np.clip(abs(mixing[0, 2]), 0.0, 1.0))
    theta13 = math_asin(sine13)
    theta12 = math_atan2(abs(mixing[0, 1]), abs(mixing[0, 0]))
    theta23 = math_atan2(abs(mixing[1, 2]), abs(mixing[2, 2]))
    sine12, cosine12 = np.sin(theta12), np.cos(theta12)
    sine23, cosine23 = np.sin(theta23), np.cos(theta23)
    cosine13 = np.cos(theta13)
    denominator = (
        cosine12
        * sine12
        * cosine13**2
        * sine13
        * cosine23
        * sine23
    )
    if abs(denominator) < 1.0e-12:
        delta = 0.0
    else:
        jarlskog = np.imag(
            mixing[0, 0]
            * mixing[1, 1]
            * np.conj(mixing[0, 1])
            * np.conj(mixing[1, 0])
        )
        sine_delta = float(np.clip(jarlskog / denominator, -1.0, 1.0))
        cosine_delta = (
            abs(mixing[1, 0]) ** 2
            - sine12**2 * cosine23**2
            - cosine12**2 * sine23**2 * sine13**2
        ) / (2.0 * sine12 * cosine12 * cosine23 * sine23 * sine13)
        delta = float(np.mod(np.arctan2(sine_delta, np.clip(cosine_delta, -1.0, 1.0)), 2.0 * np.pi))
    return canonical_point(
        np.r_[np.rad2deg([theta12, theta13, theta23]), np.rad2deg(delta)]
    )


def math_asin(value: float) -> float:
    return float(np.arcsin(value))


def math_atan2(y_value: float, x_value: float) -> float:
    return float(np.arctan2(y_value, x_value))


def orbit_distance(kind: str, first: np.ndarray, second: np.ndarray) -> float:
    return min(
        torus_distance(a, b)
        for a in orbit_points(kind, first)
        for b in orbit_points(kind, second)
    )


def objective_for(calculator: PhaseTorusAverage, kind: str) -> Callable[[np.ndarray], float]:
    if kind == "qutrit":
        return calculator.qutrit_sre
    if kind == "nonlocal":
        return calculator.nonlocal_value
    raise ValueError(f"unknown objective kind: {kind}")


def make_starts() -> np.ndarray:
    """Generate 256 deterministic Sobol starts plus non-data boundary anchors."""
    sampler = qmc.Sobol(d=4, scramble=True, seed=SEED)
    unit = sampler.random_base2(SOBOL_POWER)
    lower = np.array([0.0, 0.0, 0.0, 0.0])
    upper = np.array([90.0, 90.0, 90.0, 360.0])
    sobol_starts = qmc.scale(unit, lower, upper)
    # These anchors are selected from chart boundaries and symmetry-fixed
    # sections only; no experimental coordinate enters the discovery set.
    anchors = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 90.0, 0.0],
            [90.0, 0.0, 0.0, 0.0],
            [90.0, 0.0, 90.0, 0.0],
            [45.0, 45.0, 45.0, 0.0],
            [45.0, 45.0, 45.0, 90.0],
            [45.0, 45.0, 45.0, 180.0],
            [45.0, 45.0, 45.0, 270.0],
        ]
    )
    return np.vstack([sobol_starts, anchors])


def optimize_point(
    objective: Callable[[np.ndarray], float],
    start: np.ndarray,
    maximize: bool,
    maxiter: int,
) -> tuple[np.ndarray, float, bool, str, int]:
    sign = -1.0 if maximize else 1.0

    def wrapped(point: np.ndarray) -> float:
        return sign * objective(canonical_point(point))

    result = minimize(
        wrapped,
        canonical_point(start),
        method="L-BFGS-B",
        bounds=FULL_BOUNDS,
        options={
            "maxiter": maxiter,
            "ftol": 1.0e-13,
            "gtol": 2.0e-8,
            "maxls": 60,
        },
    )
    point = canonical_point(result.x)
    return point, float(objective(point)), bool(result.success), str(result.message), int(result.nfev)


@dataclass
class RawCandidate:
    point: np.ndarray
    value: float
    success: bool
    message: str
    evaluations: int
    start_index: int


@dataclass
class DiscoveryCluster:
    members: list[RawCandidate]
    maximize: bool

    @property
    def representative(self) -> RawCandidate:
        return (
            max(self.members, key=lambda row: row.value)
            if self.maximize
            else min(self.members, key=lambda row: row.value)
        )


def cluster_raw(
    candidates: list[RawCandidate],
    kind: str,
    maximize: bool,
    radius: float,
    value_tolerance: float,
) -> list[DiscoveryCluster]:
    """Cluster repeatedly reached coordinate basins before dense refinement."""
    ordered = sorted(candidates, key=lambda row: (-row.value if maximize else row.value))
    clusters: list[DiscoveryCluster] = []
    for candidate in ordered:
        assigned = False
        for cluster in clusters:
            anchor = cluster.representative
            if (
                orbit_distance(kind, candidate.point, anchor.point) <= radius
                and abs(candidate.value - anchor.value) <= value_tolerance
            ):
                cluster.members.append(candidate)
                assigned = True
                break
        if not assigned:
            clusters.append(DiscoveryCluster([candidate], maximize))
    return clusters


@dataclass
class RefinedCluster:
    representative: RawCandidate
    discovery_members: list[RawCandidate]
    source_indices: list[int]
    discovery_hit_count: int


def refine_and_cluster(
    kind: str,
    maximize: bool,
    discovery_calculator: PhaseTorusAverage,
    refinement_calculator: PhaseTorusAverage,
    starts: np.ndarray,
) -> tuple[list[RefinedCluster], list[RawCandidate], list[DiscoveryCluster]]:
    discovery_objective = objective_for(discovery_calculator, kind)
    refinement_objective = objective_for(refinement_calculator, kind)
    raw: list[RawCandidate] = []
    for index, start in enumerate(starts):
        point, value, success, message, evaluations = optimize_point(
            discovery_objective, start, maximize, maxiter=260
        )
        if np.isfinite(value):
            raw.append(RawCandidate(point, value, success, message, evaluations, index))

    discovery_clusters = cluster_raw(
        raw,
        kind,
        maximize,
        DISCOVERY_CLUSTER_RADIUS_DEG,
        DISCOVERY_CLUSTER_VALUE,
    )
    refined_candidates: list[RawCandidate] = []
    source_indices: list[int] = []
    for cluster_index, cluster in enumerate(discovery_clusters):
        # Refine the best discovery member and, when available, a second member
        # farthest from it. This catches low-grid aliasing without refining all
        # 264 starts at the expensive production resolution.
        members = sorted(
            cluster.members,
            key=lambda row: (-row.value if maximize else row.value),
        )
        chosen = [members[0]]
        if len(members) > 1 and MAX_REFINEMENT_SEEDS_PER_DISCOVERY_CLUSTER > 1:
            chosen.append(
                max(
                    members[1:],
                    key=lambda row: torus_distance(row.point, members[0].point),
                )
            )
        for member in chosen:
            point, value, success, message, evaluations = optimize_point(
                refinement_objective, member.point, maximize, maxiter=700
            )
            refined_candidates.append(
                RawCandidate(point, value, success, message, evaluations, member.start_index)
            )
            source_indices.append(cluster_index)

    # Cluster the production-resolution endpoints, identifying only the exact
    # symmetry orbit listed in orbit_points; unrelated extrema remain separate.
    refined_ordered = sorted(
        range(len(refined_candidates)),
        key=lambda index: (-refined_candidates[index].value if maximize else refined_candidates[index].value),
    )
    final_clusters: list[RefinedCluster] = []
    for index in refined_ordered:
        candidate = refined_candidates[index]
        assigned = False
        for family in final_clusters:
            anchor = family.representative
            if (
                orbit_distance(kind, candidate.point, anchor.point) <= REFINED_CLUSTER_RADIUS_DEG
                and abs(candidate.value - anchor.value) <= REFINED_CLUSTER_VALUE
            ):
                family.discovery_members.append(candidate)
                source_index = source_indices[index]
                if source_index not in family.source_indices:
                    family.source_indices.append(source_index)
                    family.discovery_hit_count += len(discovery_clusters[source_index].members)
                assigned = True
                break
        if not assigned:
            final_clusters.append(
                RefinedCluster(
                    candidate,
                    [candidate],
                    [source_indices[index]],
                    len(discovery_clusters[source_indices[index]].members),
                )
            )
    return final_clusters, raw, discovery_clusters


def boundary_coordinates(point: np.ndarray) -> list[str]:
    names = ["theta12_deg", "theta13_deg", "theta23_deg"]
    return [
        names[index]
        for index, value in enumerate(point[:3])
        if min(abs(value), abs(value - 90.0)) <= BOUNDARY_TOLERANCE_DEG
    ]


def local_direction_check(
    objective: Callable[[np.ndarray], float],
    point: np.ndarray,
    maximize: bool,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    center = objective(point)
    rows = []
    for scale in LOCAL_CHECK_SCALES_DEG:
        directions = rng.normal(size=(LOCAL_CHECK_DIRECTIONS, 4))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        values = []
        for direction in directions:
            candidate = canonical_point(point + scale * direction)
            candidate[:3] = np.clip(candidate[:3], 0.0, 90.0)
            values.append(objective(candidate))
        signed_improvements = (
            np.asarray(values) - center if maximize else center - np.asarray(values)
        )
        rows.append(
            {
                "radius_deg": scale,
                "directions": LOCAL_CHECK_DIRECTIONS,
                "largest_improvement": float(np.max(signed_improvements)),
            }
        )
    return {"seed": seed, "checks": rows}


def derivatives_record(objective: Callable[[np.ndarray], float], point: np.ndarray) -> dict:
    gradient, hessian = finite_derivatives(objective, point, DERIVATIVE_STEPS_DEG)
    eigenvalues = np.linalg.eigvalsh(hessian)
    return {
        "gradient_per_degree": gradient.tolist(),
        "gradient_norm_per_degree": float(np.linalg.norm(gradient)),
        "hessian_eigenvalues_per_degree2": eigenvalues.tolist(),
        "hessian_per_degree2": hessian.tolist(),
        "negative_definite": bool(np.max(eigenvalues) < -1.0e-12),
        "positive_definite": bool(np.min(eigenvalues) > 1.0e-12),
    }


def family_record(
    kind: str,
    maximize: bool,
    family: RefinedCluster,
    calculator: PhaseTorusAverage,
    family_index: int,
) -> dict:
    objective = objective_for(calculator, kind)
    point = canonical_point(family.representative.point)
    orbit = orbit_points(kind, point)
    orbit_values = [objective(member) for member in orbit]
    value = objective(point)
    record = {
        "type": "maximum" if maximize else "minimum",
        "family_index": family_index,
        "representative_point_deg": point.tolist(),
        "value": float(value),
        "orbit_points_deg": [member.tolist() for member in orbit],
        "orbit_values": [float(number) for number in orbit_values],
        "orbit_value_spread": float(np.ptp(orbit_values)),
        "orbit_size": len(orbit),
        "basin_hits_at_discovery": family.discovery_hit_count,
        "discovery_cluster_indices": sorted(set(family.source_indices)),
        "boundary_coordinates": boundary_coordinates(point),
        "interior_chart_point": len(boundary_coordinates(point)) == 0,
        "optimizer_success_for_representative": bool(family.representative.success),
        "optimizer_message": family.representative.message,
        "optimizer_function_evaluations": family.representative.evaluations,
        "derivatives": derivatives_record(objective, point),
        "local_direction_check": local_direction_check(
            objective, point, maximize, seed=SEED + 10000 + family_index + (0 if maximize else 1000)
        ),
    }
    return record


def direction_check_maximum_improvement(family: dict) -> float:
    checks = family.get("local_direction_check", {}).get("checks", [])
    return max((float(row["largest_improvement"]) for row in checks), default=float("inf"))


def add_validation_status(family: dict) -> None:
    """Classify the numerical evidence without treating a saddle as an extremum."""
    gradient_norm = float(family["derivatives"]["gradient_norm_per_degree"])
    direction_improvement = direction_check_maximum_improvement(family)
    orbit_spread = float(family["orbit_value_spread"])
    stationary = gradient_norm <= 1.0e-5
    direction_pass = direction_improvement <= 2.0e-8
    orbit_pass = orbit_spread <= 2.0e-7
    if family["type"] == "maximum":
        hessian_pass = bool(family["derivatives"]["negative_definite"])
    else:
        hessian_pass = bool(family["derivatives"]["positive_definite"])

    strict_interior = bool(
        family["interior_chart_point"]
        and stationary
        and direction_pass
        and orbit_pass
        and hessian_pass
    )
    boundary_candidate = bool(
        not family["interior_chart_point"]
        and direction_pass
        and orbit_pass
    )
    family["validation"] = {
        "stationary_gradient_tolerance_per_degree": 1.0e-5,
        "stationary_gradient_pass": stationary,
        "direction_improvement_tolerance": 2.0e-8,
        "direction_check_pass": direction_pass,
        "largest_directional_improvement": direction_improvement,
        "hessian_sign_pass": hessian_pass,
        "orbit_value_tolerance": 2.0e-7,
        "orbit_value_pass": orbit_pass,
        "strict_validated_interior_extremum": strict_interior,
        "validated_boundary_candidate": boundary_candidate,
        "status": (
            "strict_interior_extremum"
            if strict_interior
            else "boundary_candidate"
            if boundary_candidate
            else "rejected_stationary_candidate"
        ),
    }


def recompute_orbit_record(
    family: dict,
    kind: str,
    calculator: PhaseTorusAverage,
) -> None:
    objective = objective_for(calculator, kind)
    point = np.asarray(family["representative_point_deg"], dtype=float)
    orbit = orbit_points(kind, point)
    values = [objective(member) for member in orbit]
    family["orbit_points_deg"] = [member.tolist() for member in orbit]
    family["orbit_values"] = [float(value) for value in values]
    family["orbit_value_spread"] = float(np.ptp(values))
    family["orbit_size"] = len(orbit)
    add_validation_status(family)


def merge_existing_symmetry_families(
    families: list[dict], kind: str, calculator: PhaseTorusAverage
) -> list[dict]:
    """Merge production representatives under the full verified orbit."""
    for family in families:
        recompute_orbit_record(family, kind, calculator)
    output: list[dict] = []
    for family_type in ("maximum", "minimum"):
        candidates = [row for row in families if row["type"] == family_type]
        candidates.sort(
            key=lambda row: -float(row["value"]) if family_type == "maximum" else float(row["value"])
        )
        merged: list[dict] = []
        for candidate in candidates:
            point = np.asarray(candidate["representative_point_deg"], dtype=float)
            match = None
            for retained in merged:
                retained_orbit = np.asarray(retained["orbit_points_deg"], dtype=float)
                distance_to_retained_orbit = min(
                    torus_distance(point, member) for member in retained_orbit
                )
                if (
                    distance_to_retained_orbit <= REFINED_CLUSTER_RADIUS_DEG
                    and abs(float(candidate["value"]) - float(retained["value"]))
                    <= REFINED_CLUSTER_VALUE
                ):
                    match = retained
                    break
            if match is None:
                copied = dict(candidate)
                copied["merged_source_family_indices"] = [candidate["family_index"]]
                merged.append(copied)
            else:
                match["merged_source_family_indices"].append(candidate["family_index"])
                match["basin_hits_at_discovery"] = int(
                    match.get("basin_hits_at_discovery", 0)
                ) + int(candidate.get("basin_hits_at_discovery", 0))
                match["discovery_cluster_indices"] = sorted(
                    set(match.get("discovery_cluster_indices", []))
                    | set(candidate.get("discovery_cluster_indices", []))
                )

        for index, family in enumerate(merged):
            family["family_index"] = index
            add_validation_status(family)
        output.extend(merged)
    return output


def delta_profile_record(
    family: dict,
    kind: str,
    calculator: PhaseTorusAverage,
) -> dict:
    objective = objective_for(calculator, kind)
    point = np.asarray(family["representative_point_deg"], dtype=float)
    probes = np.linspace(0.0, 360.0, 13)[:-1]
    values = np.asarray([objective(np.r_[point[:3], phase]) for phase in probes])
    span = float(np.ptp(values))
    return {
        "probe_phases_deg": probes.tolist(),
        "value_span": span,
        "delta_flat_tolerance": 1.0e-9,
        "delta_flat": bool(span < 1.0e-9),
    }


def validated_interior_families(
    families: list[dict], family_type: str
) -> list[dict]:
    return [
        family
        for family in families
        if family["type"] == family_type
        and family.get("validation", {}).get("strict_validated_interior_extremum", False)
    ]


def angle_only_distance_record(family: dict, reference_angles: np.ndarray) -> dict:
    orbit = np.asarray(family["orbit_points_deg"], dtype=float)
    distances = np.linalg.norm(orbit[:, :3] - reference_angles[None, :], axis=1)
    minimum = float(np.min(distances))
    selected = orbit[np.isclose(distances, minimum, atol=1.0e-7, rtol=0.0)]
    unique_angles: list[list[float]] = []
    phases: list[float] = []
    for point in selected:
        if not any(np.linalg.norm(point[:3] - np.asarray(row)) < 1.0e-7 for row in unique_angles):
            unique_angles.append(point[:3].tolist())
        phases.append(float(point[3] % 360.0))
    return {
        "distance_3d_deg": minimum,
        "nearest_angle_representatives_deg": unique_angles,
        "phase_orbit_after_selection_deg": sorted(set(round(phase, 10) for phase in phases)),
    }


def angle_only_selector(
    families: list[dict],
    reference_angles: np.ndarray,
    reported_qutrit: np.ndarray,
) -> dict:
    ranking = []
    for family in families:
        entry = angle_only_distance_record(family, reference_angles)
        entry.update(
            {
                "family_index": family["family_index"],
                "value": family["value"],
                "representative_point_deg": family["representative_point_deg"],
                "is_reported_qutrit_orbit": orbit_distance(
                    "qutrit",
                    np.asarray(family["representative_point_deg"]),
                    reported_qutrit,
                )
                < 0.05,
            }
        )
        ranking.append(entry)
    ranking.sort(key=lambda row: row["distance_3d_deg"])
    selected = ranking[0]
    reported_rank = next(
        (index + 1 for index, row in enumerate(ranking) if row["is_reported_qutrit_orbit"]),
        None,
    )
    return {
        "selector": (
            "Minimize Euclidean distance in (theta12, theta13, theta23) over each "
            "validated interior qutrit maximum orbit; delta_CP is absent from the selector."
        ),
        "terminology": "angle-only selection",
        "reference_angles_deg": reference_angles.tolist(),
        "candidate_count": len(ranking),
        "selected": selected,
        "selected_rank": 1,
        "second_nearest_distance_3d_deg": (
            ranking[1]["distance_3d_deg"] if len(ranking) > 1 else None
        ),
        "selection_margin_deg": (
            ranking[1]["distance_3d_deg"] - ranking[0]["distance_3d_deg"]
            if len(ranking) > 1
            else None
        ),
        "reported_qutrit_orbit_rank": reported_rank,
        "ranking": ranking,
    }


def fixed_qutrit_nonlocal_angle_ranking(
    qutrit_family: dict,
    nonlocal_families: list[dict],
    reported_nonlocal: np.ndarray,
) -> dict:
    qutrit_orbit = np.asarray(qutrit_family["orbit_points_deg"], dtype=float)
    ranking = []
    for family in nonlocal_families:
        nonlocal_orbit = np.asarray(family["orbit_points_deg"], dtype=float)
        candidates = [
            (
                float(np.linalg.norm(q_point[:3] - n_point[:3])),
                q_point,
                n_point,
            )
            for q_point in qutrit_orbit
            for n_point in nonlocal_orbit
        ]
        distance, q_point, n_point = min(candidates, key=lambda row: row[0])
        ranking.append(
            {
                "nonlocal_family_index": family["family_index"],
                "distance_3d_deg": distance,
                "qutrit_orbit_member_deg": q_point.tolist(),
                "nonlocal_orbit_member_deg": n_point.tolist(),
                "nonlocal_value": family["value"],
                "is_reported_nonlocal_orbit": orbit_distance(
                    "nonlocal",
                    np.asarray(family["representative_point_deg"]),
                    reported_nonlocal,
                )
                < 0.05,
            }
        )
    ranking.sort(key=lambda row: row["distance_3d_deg"])
    reported_rank = next(
        (index + 1 for index, row in enumerate(ranking) if row["is_reported_nonlocal_orbit"]),
        None,
    )
    return {
        "selector": (
            "After fixing the angle-only-selected qutrit maximum family, minimize d3 over "
            "each validated interior nonlocal maximum orbit; neither CP phase enters d3."
        ),
        "qutrit_family_index": qutrit_family["family_index"],
        "candidate_count": len(ranking),
        "selected": ranking[0],
        "second_nearest_distance_3d_deg": (
            ranking[1]["distance_3d_deg"] if len(ranking) > 1 else None
        ),
        "selection_margin_deg": (
            ranking[1]["distance_3d_deg"] - ranking[0]["distance_3d_deg"]
            if len(ranking) > 1
            else None
        ),
        "reported_nonlocal_orbit_rank": reported_rank,
        "ranking": ranking,
    }


def cross_qutrit_nearest_neighbor_ranking(
    qutrit_families: list[dict],
    nonlocal_families: list[dict],
    target_qutrit_family_index: int,
) -> dict:
    """Rank every qutrit maximum by its nearest nonlocal angular neighbor."""
    ranking = []
    for qutrit_family in qutrit_families:
        qutrit_orbit = np.asarray(qutrit_family["orbit_points_deg"], dtype=float)
        candidates = []
        for nonlocal_family in nonlocal_families:
            nonlocal_orbit = np.asarray(nonlocal_family["orbit_points_deg"], dtype=float)
            point_pairs = [
                (
                    float(np.linalg.norm(q_point[:3] - n_point[:3])),
                    q_point,
                    n_point,
                )
                for q_point in qutrit_orbit
                for n_point in nonlocal_orbit
            ]
            distance, q_point, n_point = min(point_pairs, key=lambda row: row[0])
            candidates.append(
                (distance, nonlocal_family["family_index"], q_point, n_point)
            )
        distance, nonlocal_index, q_point, n_point = min(
            candidates, key=lambda row: row[0]
        )
        ranking.append(
            {
                "qutrit_family_index": qutrit_family["family_index"],
                "nearest_nonlocal_family_index": nonlocal_index,
                "nearest_distance_3d_deg": distance,
                "qutrit_orbit_member_deg": q_point.tolist(),
                "nonlocal_orbit_member_deg": n_point.tolist(),
            }
        )
    ranking.sort(key=lambda row: row["nearest_distance_3d_deg"])
    target_rank_zero = next(
        index
        for index, row in enumerate(ranking)
        if row["qutrit_family_index"] == target_qutrit_family_index
    )
    target_distance = ranking[target_rank_zero]["nearest_distance_3d_deg"]
    return {
        "diagnostic_only_selector_is_unchanged": True,
        "scope": (
            "For each strict interior qutrit maximum family, minimize d3 over all "
            "strict physical nonlocal maximum orbits; rank the resulting nearest-neighbor distances."
        ),
        "qutrit_family_count": len(ranking),
        "nonlocal_family_count": len(nonlocal_families),
        "target_qutrit_family_index": target_qutrit_family_index,
        "target_nearest_neighbor_distance_3d_deg": target_distance,
        "target_rank": target_rank_zero + 1,
        "families_with_distance_less_than_or_equal_to_target": sum(
            row["nearest_distance_3d_deg"] <= target_distance + 1.0e-9
            for row in ranking
        ),
        "global_smallest_distance_3d_deg": ranking[0]["nearest_distance_3d_deg"],
        "second_smallest_distance_3d_deg": (
            ranking[1]["nearest_distance_3d_deg"] if len(ranking) > 1 else None
        ),
        "gap_target_minus_global_smallest_deg": (
            target_distance - ranking[0]["nearest_distance_3d_deg"]
        ),
        "next_distance_above_target_deg": (
            ranking[target_rank_zero + 1]["nearest_distance_3d_deg"]
            if target_rank_zero + 1 < len(ranking)
            else None
        ),
        "target_is_unique_global_smallest": target_rank_zero == 0
        and sum(
            abs(row["nearest_distance_3d_deg"] - target_distance) <= 1.0e-9
            for row in ranking
        )
        == 1,
        "ranking": ranking,
    }


def distance_to_point(kind: str, family: dict, reference: np.ndarray) -> float:
    return min(torus_distance(member, reference) for member in family["orbit_points_deg"])


def phase_look_elsewhere(families: Iterable[dict], reference_phase: float) -> dict:
    rows = []
    for family in families:
        phases = [float(point[3]) for point in family["orbit_points_deg"]]
        rows.append(
            {
                "family_index": family["family_index"],
                "type": family["type"],
                "nearest_phase_deg": float(min(periodic_distance(reference_phase, phase) for phase in phases)),
                "orbit_phases_deg": sorted(phases),
            }
        )
    rows.sort(key=lambda row: row["nearest_phase_deg"])
    return {
        "reference_phase_deg": reference_phase,
        "nearest_over_all_families_deg": rows[0]["nearest_phase_deg"] if rows else None,
        "nearest_family_index": rows[0]["family_index"] if rows else None,
        "nearest_family_type": rows[0]["type"] if rows else None,
        "families": rows,
    }


def cross_functional_pairs(
    qutrit_families: list[dict],
    nonlocal_families: list[dict],
    interior_only: bool = False,
    validated_only: bool = False,
) -> dict:
    maxima_q = [family for family in qutrit_families if family["type"] == "maximum"]
    maxima_n = [family for family in nonlocal_families if family["type"] == "maximum"]
    if interior_only:
        maxima_q = [family for family in maxima_q if family["interior_chart_point"]]
        maxima_n = [family for family in maxima_n if family["interior_chart_point"]]
    if validated_only:
        maxima_q = [
            family
            for family in maxima_q
            if family.get("validation", {}).get("strict_validated_interior_extremum", False)
        ]
        maxima_n = [
            family
            for family in maxima_n
            if family.get("validation", {}).get("strict_validated_interior_extremum", False)
        ]
    pairs = []
    for q_index, q_family in enumerate(maxima_q):
        for n_index, n_family in enumerate(maxima_n):
            pair_candidates = [
                (
                    torus_distance(np.asarray(q_point), np.asarray(n_point)),
                    float(np.linalg.norm(np.asarray(q_point)[:3] - np.asarray(n_point)[:3])),
                    q_point,
                    n_point,
                )
                for q_point in q_family["orbit_points_deg"]
                for n_point in n_family["orbit_points_deg"]
            ]
            best = min(pair_candidates, key=lambda row: (row[0], row[1]))
            pairs.append(
                {
                    "qutrit_family_index": q_family["family_index"],
                    "nonlocal_family_index": n_family["family_index"],
                    "distance_4d_deg": best[0],
                    "distance_3d_deg": best[1],
                    "qutrit_point_deg": best[2],
                    "nonlocal_point_deg": best[3],
                }
            )
    pairs.sort(key=lambda row: (row["distance_4d_deg"], row["distance_3d_deg"]))
    return {
        "comparison_scope": (
            "interior retained maximum families; no NuFIT coordinate used"
            if interior_only
            else "all retained maximum families, including chart-boundary families; no NuFIT coordinate used"
        ),
        "interior_only": interior_only,
        "validated_only": validated_only,
        "pair_count": len(pairs),
        "nearest_pair": pairs[0] if pairs else None,
        "pairs_sorted_by_distance": pairs,
    }


def nearest_qutrit_to_reference(
    families: list[dict], reference: np.ndarray
) -> dict | None:
    if not families:
        return None
    ranking = sorted(
        (
            {
                "family_index": family["family_index"],
                "type": family["type"],
                "distance_4d_deg": distance_to_point("qutrit", family, reference),
                "representative_point_deg": family["representative_point_deg"],
                "nearest_orbit_member_deg": min(
                    family["orbit_points_deg"],
                    key=lambda member: torus_distance(np.asarray(member), reference),
                ),
                "value": family["value"],
                "validation_status": family.get("validation", {}).get("status"),
            }
            for family in families
        ),
        key=lambda row: row["distance_4d_deg"],
    )
    return {"nearest": ranking[0], "ranking": ranking}


def augment_catalogue_result(result: dict) -> dict:
    """Apply full symmetry reduction and derived selectors to a completed scan."""
    refinement_nodes = int(result["scope"]["refinement_nodes_per_phase"])
    calculator = PhaseTorusAverage(refinement_nodes)
    for kind in ("qutrit", "nonlocal"):
        result["families"][kind] = merge_existing_symmetry_families(
            result["families"][kind], kind, calculator
        )

    qutrit_families = result["families"]["qutrit"]
    nonlocal_families = result["families"]["nonlocal"]
    # A delta-flat boundary family carries no physical phase coordinate. Keep
    # it in the landscape catalogue but exclude it from phase look-elsewhere
    # rankings, where its optimizer-returned phase would otherwise be arbitrary.
    for family in qutrit_families:
        family["delta_profile"] = delta_profile_record(family, "qutrit", calculator)
    for family in nonlocal_families:
        family["delta_profile"] = delta_profile_record(family, "nonlocal", calculator)

    qutrit_strict_maxima = validated_interior_families(qutrit_families, "maximum")
    qutrit_strict_minima = validated_interior_families(qutrit_families, "minimum")
    nonlocal_strict_maxima = validated_interior_families(nonlocal_families, "maximum")
    nonlocal_strict_minima = validated_interior_families(nonlocal_families, "minimum")
    qutrit_maximum_candidates = [
        family for family in qutrit_families if family["type"] == "maximum"
    ]
    nonlocal_maximum_candidates = [
        family for family in nonlocal_families if family["type"] == "maximum"
    ]
    result["validation_summary"] = {
        "interior_qutrit_maximum_candidates_before_hessian_gate": sum(
            family["interior_chart_point"] for family in qutrit_maximum_candidates
        ),
        "strict_validated_interior_qutrit_maxima": len(qutrit_strict_maxima),
        "strict_validated_interior_qutrit_minima": len(qutrit_strict_minima),
        "interior_nonlocal_maximum_families_after_full_orbit_reduction_before_hessian_gate": sum(
            family["interior_chart_point"] for family in nonlocal_maximum_candidates
        ),
        "strict_validated_interior_nonlocal_maxima": len(nonlocal_strict_maxima),
        "strict_validated_interior_nonlocal_minima": len(nonlocal_strict_minima),
        "qutrit_boundary_candidates": sum(
            family["validation"]["validated_boundary_candidate"]
            for family in qutrit_families
        ),
        "nonlocal_boundary_candidates": sum(
            family["validation"]["validated_boundary_candidate"]
            for family in nonlocal_families
        ),
        "rule": (
            "Strict interior extrema require gradient norm <=1e-5/deg, the correct "
            "definite Hessian sign, no improving sampled direction above 2e-8, and "
            "symmetry-orbit value spread <=2e-7. Boundary candidates are reported separately."
        ),
    }
    result["symmetry_reduction_summary"] = {
        "qutrit_maximum_families_before_full_orbit_postprocessing": int(
            result["scan_meta"]["qutrit"]["maximum"]["retained_family_count_after_refinement"]
        ),
        "qutrit_maximum_families_after_verified_orbit_reduction": len(qutrit_maximum_candidates),
        "nonlocal_maximum_families_before_full_row_column_orbit_reduction": int(
            result["scan_meta"]["nonlocal"]["maximum"]["retained_family_count_after_refinement"]
        ),
        "nonlocal_maximum_families_after_full_row_column_orbit_reduction": len(nonlocal_maximum_candidates),
        "nonlocal_interior_maximum_families_after_reduction_before_hessian_gate": sum(
            family["interior_chart_point"] for family in nonlocal_maximum_candidates
        ),
    }

    reported_qutrit = np.array(
        [35.622193604892814, 12.551988478741846, 54.8784764717809, 215.95945717618926]
    )
    reported_nonlocal = np.array(
        [35.90306206553739, 11.9843439239193, 54.09693744886832, 180.0]
    )
    references = {
        "NuFIT_6.1_NO": np.asarray(ORDERINGS["NO"]["best_fit"][:3], dtype=float),
        "NuFIT_6.1_IO": np.asarray(ORDERINGS["IO"]["best_fit"][:3], dtype=float),
        "historical_anchor": np.array([33.41, 8.58, 49.10]),
    }
    selectors = {
        label: angle_only_selector(qutrit_strict_maxima, reference, reported_qutrit)
        for label, reference in references.items()
    }
    phase_references = {
        "NuFIT_6.1_NO": 212.0,
        "NuFIT_6.1_IO": 274.0,
        "historical_anchor": 197.0,
    }
    for label, entry in selectors.items():
        phase_orbit = entry["selected"]["phase_orbit_after_selection_deg"]
        entry["post_selection_phase_comparison"] = {
            "reference_phase_deg": phase_references[label],
            "nearest_selected_orbit_phase_deg": min(
                phase_orbit,
                key=lambda phase: periodic_distance(phase_references[label], phase),
            ),
            "nearest_phase_distance_deg": min(
                periodic_distance(phase_references[label], phase)
                for phase in phase_orbit
            ),
            "phase_was_not_used_by_selector": True,
        }
    selected_indices = {
        entry["selected"]["family_index"] for entry in selectors.values()
    }
    common_selected = len(selected_indices) == 1
    selected_family = next(
        family
        for family in qutrit_strict_maxima
        if family["family_index"] == selectors["historical_anchor"]["selected"]["family_index"]
    )
    recurrence = fixed_qutrit_nonlocal_angle_ranking(
        selected_family, nonlocal_strict_maxima, reported_nonlocal
    )
    recurrence["cross_qutrit_rank"] = cross_qutrit_nearest_neighbor_ranking(
        qutrit_strict_maxima,
        nonlocal_strict_maxima,
        selected_family["family_index"],
    )
    result["angle_only_selection"] = {
        "definition": (
            "Only theta12, theta13, and theta23 enter every distance in this section. "
            "delta_CP is inspected only after a qutrit family has been selected."
        ),
        "recommended_terminology": "angle-only selection",
        "validated_interior_qutrit_maximum_count": len(qutrit_strict_maxima),
        "references": selectors,
        "all_references_select_same_family": common_selected,
        "common_selected_family_index": (
            next(iter(selected_indices)) if common_selected else None
        ),
        "common_selected_is_reported_qutrit_orbit": bool(
            common_selected
            and all(
                entry["selected"]["is_reported_qutrit_orbit"]
                for entry in selectors.values()
            )
        ),
        "fixed_qutrit_to_nonlocal_angular_recurrence": recurrence,
        "angular_recurrence_supported": bool(
            recurrence["reported_nonlocal_orbit_rank"] == 1
            and recurrence["selected"]["is_reported_nonlocal_orbit"]
        ),
        "data_free_global_angular_uniqueness_supported": bool(
            recurrence["cross_qutrit_rank"]["target_is_unique_global_smallest"]
        ),
    }

    all_pairs = cross_functional_pairs(qutrit_families, nonlocal_families)
    strict_pairs = cross_functional_pairs(
        qutrit_strict_maxima,
        nonlocal_strict_maxima,
        interior_only=True,
        validated_only=True,
    )
    result["cross_functional_maximum_pairs"] = all_pairs
    result["cross_functional_validated_interior_maximum_pairs"] = strict_pairs

    reference_pair_distance_4d = min(
        torus_distance(q_point, n_point)
        for q_point in orbit_points("qutrit", reported_qutrit)
        for n_point in orbit_points("nonlocal", reported_nonlocal)
    )
    reference_pair_distance_3d = min(
        float(np.linalg.norm(q_point[:3] - n_point[:3]))
        for q_point in orbit_points("qutrit", reported_qutrit)
        for n_point in orbit_points("nonlocal", reported_nonlocal)
    )
    strict_nearest = strict_pairs["nearest_pair"]
    result["headline_pair_diagnostic"] = {
        "reported_qutrit_point_deg": reported_qutrit.tolist(),
        "reported_nonlocal_point_deg": reported_nonlocal.tolist(),
        "reported_pair_orbit_distance_4d_deg": reference_pair_distance_4d,
        "reported_pair_orbit_distance_3d_deg": reference_pair_distance_3d,
        "validated_interior_catalogue_nearest_pair": strict_nearest,
        "reported_pair_is_unique_nearest_in_full_4d": bool(
            strict_nearest is not None
            and abs(strict_nearest["distance_4d_deg"] - reference_pair_distance_4d) < 1.0e-5
        ),
        "reported_pair_is_unique_nearest_after_fixed_qutrit_angle_only_selection": bool(
            recurrence["reported_nonlocal_orbit_rank"] == 1
        ),
        "conclusion": (
            "The reported pair is not the nearest cross-functional orbit pair in the "
            "data-free unrestricted full-4D comparison. It is the unique nearest by d3 "
            "among validated nonlocal maxima after fixing the qutrit family chosen by the "
            "three-angle reference."
        ),
    }

    nearest_to_nufit = {}
    for ordering in ("NO", "IO"):
        reference = np.asarray(ORDERINGS[ordering]["best_fit"], dtype=float)
        all_result = nearest_qutrit_to_reference(qutrit_families, reference)
        strict_result = nearest_qutrit_to_reference(
            qutrit_strict_maxima + qutrit_strict_minima, reference
        )
        strict_max_result = nearest_qutrit_to_reference(qutrit_strict_maxima, reference)
        nearest_to_nufit[ordering] = {
            "reference_point_deg": reference.tolist(),
            "nearest_over_all_retained_candidates": all_result["nearest"],
            "nearest_validated_interior_extremum": (
                strict_result["nearest"] if strict_result else None
            ),
            "nearest_validated_interior_maximum": (
                strict_max_result["nearest"] if strict_max_result else None
            ),
            "validated_interior_extremum_ranking": (
                strict_result["ranking"] if strict_result else []
            ),
        }
    result["nearest_qutrit_extrema_to_nufit"] = nearest_to_nufit

    phase_sensitive_retained = [
        family
        for family in qutrit_families
        if not family["delta_profile"]["delta_flat"]
    ]
    strict_phase_sensitive = [
        family
        for family in qutrit_strict_maxima + qutrit_strict_minima
        if not family["delta_profile"]["delta_flat"]
    ]
    strict_max_phase_sensitive = [
        family
        for family in qutrit_strict_maxima
        if not family["delta_profile"]["delta_flat"]
    ]
    result["qutrit_phase_look_elsewhere"] = {
        "phase_flat_policy": (
            "Families with phase-profile span <1e-9 are excluded because their returned "
            "delta coordinate is arbitrary."
        ),
        "retained_phase_sensitive_extrema": {
            "NO_212_deg": phase_look_elsewhere(phase_sensitive_retained, 212.0),
            "IO_274_deg": phase_look_elsewhere(phase_sensitive_retained, 274.0),
        },
        "validated_interior_phase_sensitive_extrema": {
            "NO_212_deg": phase_look_elsewhere(strict_phase_sensitive, 212.0),
            "IO_274_deg": phase_look_elsewhere(strict_phase_sensitive, 274.0),
        },
        "validated_interior_phase_sensitive_maxima": {
            "NO_212_deg": phase_look_elsewhere(strict_max_phase_sensitive, 212.0),
            "IO_274_deg": phase_look_elsewhere(strict_max_phase_sensitive, 274.0),
        },
    }
    result["symmetry_handling"]["nonlocal_orbit"] = [
        "all 6 row permutations of the PMNS matrix",
        "all 6 column permutations of the PMNS matrix",
        "complex conjugation",
        "standard-chart extraction from moduli and the Jarlskog invariant",
    ]
    result["symmetry_handling"]["qutrit_noninvariance_warning"] = (
        "The qutrit SRE is not invariant under arbitrary PMNS row/column permutations; "
        "only its explicitly value-verified conjugation/simultaneous-complement orbit is merged."
    )
    qutrit_value_ranking = sorted(
        qutrit_strict_maxima, key=lambda family: family["value"], reverse=True
    )
    nonlocal_value_ranking = sorted(
        nonlocal_strict_maxima, key=lambda family: family["value"], reverse=True
    )
    reported_qutrit_value_rank = next(
        index + 1
        for index, family in enumerate(qutrit_value_ranking)
        if orbit_distance(
            "qutrit", np.asarray(family["representative_point_deg"]), reported_qutrit
        )
        < 0.05
    )
    reported_nonlocal_value_rank = next(
        index + 1
        for index, family in enumerate(nonlocal_value_ranking)
        if orbit_distance(
            "nonlocal", np.asarray(family["representative_point_deg"]), reported_nonlocal
        )
        < 0.05
    )
    result["value_rankings"] = {
        "scope": "strict validated interior maxima after complete verified-orbit reduction",
        "qutrit": [
            {
                "rank": index + 1,
                "family_index": family["family_index"],
                "value": family["value"],
                "representative_point_deg": family["representative_point_deg"],
            }
            for index, family in enumerate(qutrit_value_ranking)
        ],
        "nonlocal": [
            {
                "rank": index + 1,
                "family_index": family["family_index"],
                "value": family["value"],
                "representative_point_deg": family["representative_point_deg"],
            }
            for index, family in enumerate(nonlocal_value_ranking)
        ],
        "reported_qutrit_orbit_value_rank": reported_qutrit_value_rank,
        "reported_nonlocal_orbit_value_rank": reported_nonlocal_value_rank,
        "reported_qutrit_value": qutrit_value_ranking[reported_qutrit_value_rank - 1]["value"],
        "highest_qutrit_value_found": qutrit_value_ranking[0]["value"],
        "reported_qutrit_to_highest_value_ratio": (
            qutrit_value_ranking[reported_qutrit_value_rank - 1]["value"]
            / qutrit_value_ranking[0]["value"]
        ),
        "reported_nonlocal_value": nonlocal_value_ranking[reported_nonlocal_value_rank - 1]["value"],
        "highest_nonlocal_value_found": nonlocal_value_ranking[0]["value"],
        "reported_nonlocal_to_highest_value_ratio": (
            nonlocal_value_ranking[reported_nonlocal_value_rank - 1]["value"]
            / nonlocal_value_ranking[0]["value"]
        ),
        "reported_qutrit_is_global_highest_found": reported_qutrit_value_rank == 1,
        "reported_nonlocal_is_global_highest_found": reported_nonlocal_value_rank == 1,
    }
    return result


def catalogue(args: argparse.Namespace) -> dict:
    starts = make_starts()
    discovery_calculator = PhaseTorusAverage(args.discovery_nodes)
    refinement_calculator = PhaseTorusAverage(args.refinement_nodes)
    all_families: dict[str, list[dict]] = {}
    scan_meta: dict[str, dict] = {}

    for kind in ("qutrit", "nonlocal"):
        kind_records: list[dict] = []
        kind_meta: dict[str, dict] = {}
        for maximize in (True, False):
            final_clusters, raw, discovery_clusters = refine_and_cluster(
                kind,
                maximize,
                discovery_calculator,
                refinement_calculator,
                starts,
            )
            records = [
                family_record(kind, maximize, family, refinement_calculator, index)
                for index, family in enumerate(final_clusters)
            ]
            # Keep maxima in descending value order and minima in ascending
            # value order. Family indices are assigned after this sort.
            records.sort(key=lambda row: (-row["value"] if maximize else row["value"]))
            for index, record in enumerate(records):
                record["family_index"] = index
            kind_records.extend(records)
            kind_meta["maximum" if maximize else "minimum"] = {
                "raw_finite_candidates": len(raw),
                "discovery_cluster_count_before_refinement": len(discovery_clusters),
                "retained_family_count_after_refinement": len(records),
                "discovery_cluster_radius_deg": DISCOVERY_CLUSTER_RADIUS_DEG,
                "discovery_cluster_value_tolerance": DISCOVERY_CLUSTER_VALUE,
                "refined_cluster_radius_deg": REFINED_CLUSTER_RADIUS_DEG,
                "refined_cluster_value_tolerance": REFINED_CLUSTER_VALUE,
            }
        # Re-index within type for distance reports.
        maxima = [row for row in kind_records if row["type"] == "maximum"]
        minima = [row for row in kind_records if row["type"] == "minimum"]
        for index, row in enumerate(maxima):
            row["family_index"] = index
        for index, row in enumerate(minima):
            row["family_index"] = index
        all_families[kind] = maxima + minima
        scan_meta[kind] = kind_meta

    qutrit_families = all_families["qutrit"]
    nonlocal_families = all_families["nonlocal"]
    qutrit_maxima = [row for row in qutrit_families if row["type"] == "maximum"]
    qutrit_extrema = qutrit_families
    no_point = np.asarray(ORDERINGS["NO"]["best_fit"], dtype=float)
    io_point = np.asarray(ORDERINGS["IO"]["best_fit"], dtype=float)
    nearest_to_nufit = {}
    for label, reference in (("NO", no_point), ("IO", io_point)):
        ranked = sorted(
            (
                {
                    "family_index": family["family_index"],
                    "type": family["type"],
                    "distance_4d_deg": distance_to_point("qutrit", family, reference),
                    "representative_point_deg": family["representative_point_deg"],
                    "nearest_orbit_member_deg": min(
                        family["orbit_points_deg"],
                        key=lambda member: torus_distance(np.asarray(member), reference),
                    ),
                    "value": family["value"],
                }
                for family in qutrit_extrema
            ),
            key=lambda row: row["distance_4d_deg"],
        )
        nearest_to_nufit[label] = {
            "reference_point_deg": reference.tolist(),
            "nearest_over_all_qutrit_extrema": ranked[0] if ranked else None,
            "nearest_qutrit_maximum": next(
                (row for row in ranked if row["type"] == "maximum"), None
            ),
            "ranking_all_extrema": ranked,
        }

    look_elsewhere = {
        "NO_212_deg": phase_look_elsewhere(qutrit_extrema, 212.0),
        "IO_274_deg": phase_look_elsewhere(qutrit_extrema, 274.0),
        "NO_212_maxima_only": phase_look_elsewhere(qutrit_maxima, 212.0),
        "IO_274_maxima_only": phase_look_elsewhere(qutrit_maxima, 274.0),
    }
    pairs = cross_functional_pairs(qutrit_families, nonlocal_families)
    interior_pairs = cross_functional_pairs(
        qutrit_families, nonlocal_families, interior_only=True
    )
    qutrit_reference = np.array([35.622193604892814, 12.551988478741846, 54.8784764717809, 215.95945717618926])
    nonlocal_reference = np.array([35.90306206553739, 11.9843439239193, 54.09693744886832, 180.0])
    reference_pair_distance = min(
        torus_distance(q_point, n_point)
        for q_point in orbit_points("qutrit", qutrit_reference)
        for n_point in orbit_points("nonlocal", nonlocal_reference)
    )
    reference_pair_distance_3d = min(
        float(np.linalg.norm(np.asarray(q_point)[:3] - np.asarray(n_point)[:3]))
        for q_point in orbit_points("qutrit", qutrit_reference)
        for n_point in orbit_points("nonlocal", nonlocal_reference)
    )
    nearest_pair = pairs["nearest_pair"]
    nearest_interior_pair = interior_pairs["nearest_pair"]

    qutrit_maxima_by_value = sorted(
        [row for row in qutrit_families if row["type"] == "maximum"],
        key=lambda row: row["value"],
        reverse=True,
    )
    nonlocal_maxima_by_value = sorted(
        [row for row in nonlocal_families if row["type"] == "maximum"],
        key=lambda row: row["value"],
        reverse=True,
    )

    return {
        "schema_version": 1,
        "scope": {
            "domain_deg": [[0.0, 90.0], [0.0, 90.0], [0.0, 90.0], [0.0, 360.0]],
            "delta_periodic": True,
            "start_count_sobol": 2**SOBOL_POWER,
            "start_count_total": len(starts),
            "sobol_seed": SEED,
            "discovery_nodes_per_phase": args.discovery_nodes,
            "refinement_nodes_per_phase": args.refinement_nodes,
            "optimizer": "bounded L-BFGS-B with canonicalized periodic delta",
            "headline_selection": "not used; all comparisons below are post hoc catalogue diagnostics",
        },
        "symmetry_handling": {
            "qutrit_orbit": [
                "delta -> -delta (complex conjugation)",
                "(theta12,theta23,delta) -> (90-theta12,90-theta23,delta)",
            ],
            "nonlocal_orbit": [
                "delta -> -delta (complex conjugation)",
                "theta12 -> 90-theta12, delta -> delta+180",
                "theta23 -> 90-theta23, delta -> delta+180",
            ],
            "orbit_value_tolerance": REFINED_CLUSTER_VALUE,
            "orbit_coordinates_are_explicit": True,
        },
        "scan_meta": scan_meta,
        "families": all_families,
        "cross_functional_maximum_pairs": pairs,
        "cross_functional_interior_maximum_pairs": interior_pairs,
        "headline_pair_diagnostic": {
            "reported_qutrit_point_deg": qutrit_reference.tolist(),
            "reported_nonlocal_point_deg": nonlocal_reference.tolist(),
            "reported_pair_orbit_distance_4d_deg": reference_pair_distance,
            "reported_pair_orbit_distance_3d_deg": reference_pair_distance_3d,
            "catalogue_nearest_pair_distance_4d_deg": (
                nearest_pair["distance_4d_deg"] if nearest_pair else None
            ),
            "catalogue_nearest_pair_distance_3d_deg": (
                nearest_pair["distance_3d_deg"] if nearest_pair else None
            ),
            "interior_catalogue_nearest_pair_distance_4d_deg": (
                nearest_interior_pair["distance_4d_deg"] if nearest_interior_pair else None
            ),
            "interior_catalogue_nearest_pair_distance_3d_deg": (
                nearest_interior_pair["distance_3d_deg"] if nearest_interior_pair else None
            ),
            "reported_pair_is_unique_nearest_in_catalogue": bool(
                nearest_pair is not None
                and abs(nearest_pair["distance_4d_deg"] - reference_pair_distance) < 1.0e-6
            ),
            "closer_pairs_exist": bool(
                nearest_pair is not None and nearest_pair["distance_4d_deg"] + 1.0e-6 < reference_pair_distance
            ),
            "closer_interior_pairs_exist": bool(
                nearest_interior_pair is not None
                and nearest_interior_pair["distance_4d_deg"] + 1.0e-6 < reference_pair_distance
            ),
            "reported_pair_is_unique_nearest_interior_catalogue": bool(
                nearest_interior_pair is not None
                and abs(nearest_interior_pair["distance_4d_deg"] - reference_pair_distance) < 1.0e-6
            ),
            "interpretation": (
                "A pair is called closer only by the four-coordinate PMNS-chart distance, "
                "minimized over the explicitly listed symmetry orbits; no experimental point enters."
            ),
        },
        "nearest_qutrit_extrema_to_nufit": nearest_to_nufit,
        "qutrit_phase_look_elsewhere": look_elsewhere,
        "value_rankings": {
            "qutrit_maxima_descending": [
                {
                    "family_index": row["family_index"],
                    "value": row["value"],
                    "representative_point_deg": row["representative_point_deg"],
                    "interior_chart_point": row["interior_chart_point"],
                }
                for row in qutrit_maxima_by_value
            ],
            "nonlocal_maxima_descending": [
                {
                    "family_index": row["family_index"],
                    "value": row["value"],
                    "representative_point_deg": row["representative_point_deg"],
                    "interior_chart_point": row["interior_chart_point"],
                }
                for row in nonlocal_maxima_by_value
            ],
        },
        "completeness_statement": (
            "The catalogue records all extrema families repeatedly reached by the deterministic "
            "multistart scan after dense-grid refinement. It is not an analytic proof that no "
            "small-basin or boundary extrema remain undiscovered."
        ),
    }


def write_report(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    q_families = result["families"]["qutrit"]
    n_families = result["families"]["nonlocal"]
    q_max = [row for row in q_families if row["type"] == "maximum"]
    n_max = [row for row in n_families if row["type"] == "maximum"]
    pair = result["headline_pair_diagnostic"]
    validation = result["validation_summary"]
    angle_selection = result["angle_only_selection"]
    recurrence = angle_selection["fixed_qutrit_to_nonlocal_angular_recurrence"]
    cross_rank = recurrence["cross_qutrit_rank"]
    strict_pair = pair["validated_interior_catalogue_nearest_pair"]
    lines = [
        "# Phase-Haar global landscape catalogue",
        "",
        "- Target: `entropy/phase_averaged_landscape_catalogue.py`",
        "- Discovery: 256 deterministic Sobol starts plus 8 non-data chart anchors.",
        "- Refinement: independent phase torus, N=61 nodes per phase.",
        "- Scope: repeated numerical extrema, not an analytic completeness proof.",
        "",
        "## Catalogue counts",
        "",
        f"- Qutrit families: {len(q_families)} total ({len(q_max)} maxima, {len(q_families)-len(q_max)} minima).",
        f"- Encoded nonlocal families: {len(n_families)} total ({len(n_max)} maxima, {len(n_families)-len(n_max)} minima).",
        "- Each family stores its explicit conjugate or row/column-exchange orbit and orbit-value residual.",
        f"- Strict validated interior qutrit maxima: {validation['strict_validated_interior_qutrit_maxima']}.",
        f"- Strict validated interior nonlocal maxima: {validation['strict_validated_interior_nonlocal_maxima']}.",
        "",
        "## Angle-only selection",
        "",
        "The selector uses only the three mixing angles. The CP phase is absent from the distance and is inspected only after a qutrit family is fixed. We call this **angle-only selection**.",
        "",
    ]
    for label, entry in angle_selection["references"].items():
        selected = entry["selected"]
        lines.append(
            f"- {label}: family {selected['family_index']} ranks 1/{entry['candidate_count']} "
            f"at d3={selected['distance_3d_deg']:.6f} deg; next={entry['second_nearest_distance_3d_deg']:.6f} deg; "
            f"margin={entry['selection_margin_deg']:.6f} deg; phase orbit read afterward is "
            f"{selected['phase_orbit_after_selection_deg']}."
        )
    lines.extend(
        [
            f"- All three angle references select the same family: **{angle_selection['all_references_select_same_family']}**.",
            f"- That family is the reported qutrit orbit: **{angle_selection['common_selected_is_reported_qutrit_orbit']}**.",
            f"- With that qutrit family fixed, the reported nonlocal orbit ranks {recurrence['reported_nonlocal_orbit_rank']}/{recurrence['candidate_count']} at d3={recurrence['selected']['distance_3d_deg']:.6f} deg; next={recurrence['second_nearest_distance_3d_deg']:.6f} deg; margin={recurrence['selection_margin_deg']:.6f} deg.",
            f"- Angular recurrence supported: **{angle_selection['angular_recurrence_supported']}**.",
            f"- Across all qutrit families, the target nearest-neighbor distance ranks {cross_rank['target_rank']}/{cross_rank['qutrit_family_count']}; the global smallest is {cross_rank['global_smallest_distance_3d_deg']:.6f} deg and {cross_rank['families_with_distance_less_than_or_equal_to_target']} families are at or below the target distance.",
            f"- Data-free global angular uniqueness supported: **{angle_selection['data_free_global_angular_uniqueness_supported']}**.",
            f"- The reported qutrit orbit ranks {result['value_rankings']['reported_qutrit_orbit_value_rank']}/{validation['strict_validated_interior_qutrit_maxima']} by objective value and reaches {100.0 * result['value_rankings']['reported_qutrit_to_highest_value_ratio']:.3f}% of the highest strict-interior qutrit maximum found.",
            f"- The reported nonlocal orbit ranks {result['value_rankings']['reported_nonlocal_orbit_value_rank']}/{validation['strict_validated_interior_nonlocal_maxima']} by objective value and reaches {100.0 * result['value_rankings']['reported_nonlocal_to_highest_value_ratio']:.3f}% of the highest strict-interior nonlocal maximum found.",
        "",
        "## Cross-functional nearest-pair test",
        "",
        f"- Reported pair orbit distance: {pair['reported_pair_orbit_distance_4d_deg']:.6f} deg.",
        f"- Reported pair angle-only orbit distance: {pair['reported_pair_orbit_distance_3d_deg']:.6f} deg.",
        f"- Nearest unrestricted validated-interior 4D pair: {strict_pair['distance_4d_deg']:.6f} deg (qutrit family {strict_pair['qutrit_family_index']}, nonlocal family {strict_pair['nonlocal_family_index']}).",
        f"- Reported pair is nearest unrestricted full-4D pair: **{pair['reported_pair_is_unique_nearest_in_full_4d']}**.",
        f"- Reported pair is nearest after the fixed-qutrit angle-only comparison: **{pair['reported_pair_is_unique_nearest_after_fixed_qutrit_angle_only_selection']}**.",
        "",
        pair["conclusion"],
        "",
        "## NuFIT diagnostics (not headline selection)",
        "",
        ]
    )
    for ordering in ("NO", "IO"):
        entry = result["nearest_qutrit_extrema_to_nufit"][ordering]
        all_nearest = entry["nearest_over_all_retained_candidates"]
        strict_nearest = entry["nearest_validated_interior_extremum"]
        strict_maximum = entry["nearest_validated_interior_maximum"]
        lines.append(
            f"- {ordering}: nearest retained candidate is family {all_nearest['family_index']} "
            f"({all_nearest['type']}) at {all_nearest['distance_4d_deg']:.6f} deg; "
            f"nearest strict interior extremum is {strict_nearest['distance_4d_deg']:.6f} deg; "
            f"nearest strict interior maximum is {strict_maximum['distance_4d_deg']:.6f} deg."
        )
    lines.extend(["", "## Look-elsewhere phase distances", ""])
    look_elsewhere = result["qutrit_phase_look_elsewhere"]
    for scope, entries in look_elsewhere.items():
        if scope == "phase_flat_policy":
            continue
        for label, entry in entries.items():
            lines.append(
                f"- {scope}, {label}: nearest phase distance = "
                f"{entry['nearest_over_all_families_deg']:.6f} deg "
                f"(family {entry['nearest_family_index']}, {entry['nearest_family_type']})."
            )
    lines.append(f"- Phase-flat policy: {look_elsewhere['phase_flat_policy']}")
    lines.extend(
        [
            "",
            "## Verification",
            "",
            "- Gradients and Hessian eigenvalues are recorded for every retained family.",
            "- Only candidates passing the gradient, Hessian-sign, random-direction, and orbit-residual gates enter the strict-interior selector rankings.",
            "- Orbit-value residuals test the stated exact symmetry transformations at N=61.",
            "- Global uniqueness remains **not established** beyond the deterministic multistart coverage and stated clustering tolerances.",
            "",
            "## > Next Up",
            "",
            "- Use the JSON ranking, rather than the NuFIT diagnostics, when stating whether the quoted pair is intrinsically nearest.",
            "- If a global-completeness claim is required, add a denser independent start ensemble and a chart-independent unitary-manifold search.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-nodes", type=int, default=DISCOVERY_N)
    parser.add_argument("--refinement-nodes", type=int, default=REFINEMENT_N)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--postprocess-existing",
        action="store_true",
        help="Recompute symmetry reduction and diagnostics from an existing output JSON",
    )
    args = parser.parse_args()
    if args.discovery_nodes >= args.refinement_nodes:
        raise ValueError("discovery-nodes must be lower than refinement-nodes")
    if args.postprocess_existing:
        result = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        result = catalogue(args)
    result = augment_catalogue_result(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(result, args.report)
    print(json.dumps({
        "qutrit_families": len(result["families"]["qutrit"]),
        "nonlocal_families": len(result["families"]["nonlocal"]),
        "validation_summary": result["validation_summary"],
        "angle_only_selection": {
            label: {
                "selected": entry["selected"],
                "candidate_count": entry["candidate_count"],
                "selection_margin_deg": entry["selection_margin_deg"],
                "reported_qutrit_orbit_rank": entry["reported_qutrit_orbit_rank"],
            }
            for label, entry in result["angle_only_selection"]["references"].items()
        },
        "fixed_qutrit_nonlocal_recurrence": result["angle_only_selection"][
            "fixed_qutrit_to_nonlocal_angular_recurrence"
        ],
        "headline_pair_diagnostic": result["headline_pair_diagnostic"],
        "nearest_qutrit_to_NO": result["nearest_qutrit_extrema_to_nufit"]["NO"]["nearest_validated_interior_extremum"],
        "nearest_qutrit_to_IO": result["nearest_qutrit_extrema_to_nufit"]["IO"]["nearest_validated_interior_extremum"],
        "look_elsewhere": {
            scope: {
                key: value["nearest_over_all_families_deg"]
                for key, value in entries.items()
            }
            for scope, entries in result["qutrit_phase_look_elsewhere"].items()
            if scope != "phase_flat_policy"
        },
        "output": str(args.output),
        "report": str(args.report),
    }, indent=2))


if __name__ == "__main__":
    main()
