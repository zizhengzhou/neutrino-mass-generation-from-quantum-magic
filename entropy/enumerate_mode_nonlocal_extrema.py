"""Numerically enumerate extrema of flavor-mode non-local magic.

This is a multistart numerical catalogue, not an analytic completeness proof.
Extrema are sought in the standard PMNS coordinate domain and clustered into
families by objective value.  Coordinates within flat or symmetry-related
families need not be unique.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from neutrino_magic_check import ORDERINGS
from neutrino_mode_nonlocal_scan import ModeNonlocalMagic


BOUNDS = np.array([[0.0, 90.0], [0.0, 90.0], [0.0, 90.0], [0.0, 360.0]])


def wrapped_delta_difference(a: float, b: float) -> float:
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def distances(point: np.ndarray, experimental: np.ndarray, delta_flat: bool) -> tuple[float, float]:
    angle_distance = float(np.linalg.norm(point[:3] - experimental[:3]))
    delta_distance = 0.0 if delta_flat else wrapped_delta_difference(point[3], experimental[3])
    return angle_distance, float(np.hypot(angle_distance, delta_distance))


def delta_is_flat(calc, point: np.ndarray, tolerance: float = 2e-8) -> bool:
    probes = np.linspace(0.0, 360.0, 13)[:-1]
    values = []
    for delta in probes:
        candidate = point.copy()
        candidate[3] = delta
        values.append(calc(candidate))
    return bool(np.ptp(values) < tolerance)


def validates_local_extremum(
    calc, point: np.ndarray, value: float, maximize: bool, seed: int
) -> bool:
    """Reject stationary points that are extrema of the opposite type."""
    rng = np.random.default_rng(seed)
    for scale in (0.002, 0.02, 0.2):
        perturbations = rng.normal(size=(192, 4))
        perturbations /= np.linalg.norm(perturbations, axis=1)[:, None]
        perturbations *= scale
        for perturbation in perturbations:
            candidate = point + perturbation
            candidate[:3] = np.clip(candidate[:3], BOUNDS[:3, 0], BOUNDS[:3, 1])
            candidate[3] %= 360.0
            nearby = calc(candidate)
            if maximize and nearby > value + 2e-9:
                return False
            if not maximize and nearby < value - 2e-9:
                return False
    return True


def optimize(calc, start: np.ndarray, maximize: bool) -> tuple[np.ndarray, float, bool]:
    sign = -1.0 if maximize else 1.0
    result = minimize(
        lambda x: sign * calc(x),
        start,
        method="L-BFGS-B",
        bounds=[tuple(x) for x in BOUNDS],
        options={"maxiter": 900, "ftol": 1e-14, "gtol": 2e-9, "maxls": 50},
    )
    point = result.x.copy()
    point[3] %= 360.0
    return point, calc(point), bool(result.success)


def representative_starts(experimental: np.ndarray, power: int, seed: int) -> np.ndarray:
    sampler = qmc.Sobol(d=4, scramble=True, seed=seed)
    unit = sampler.random_base2(power)
    starts = qmc.scale(unit, BOUNDS[:, 0], BOUNDS[:, 1])
    special = np.array([
        experimental,
        [0.0, 0.0, 0.0, 0.0],
        [45.0, 0.0, 45.0, experimental[3]],
        [0.0, 45.0, 0.0, experimental[3]],
        [90.0, 0.0, 25.225, experimental[3]],
        [45.0, 45.0, 45.0, 180.0],
        [90.0, 90.0, 90.0, 180.0],
    ])
    return np.vstack([starts, special])


def catalogue(ordering: str, power: int, discovery_steps: int, refine_steps: int) -> dict:
    data = ORDERINGS[ordering]
    experimental = np.r_[data["exp_deg"], data["delta_deg"]]
    discovery = ModeNonlocalMagic(ordering, steps=discovery_steps)
    refined = ModeNonlocalMagic(ordering, steps=refine_steps)
    starts = representative_starts(experimental, power, 9301 if ordering == "NO" else 9302)

    raw: dict[str, list[tuple[np.ndarray, float]]] = {"minimum": [], "maximum": []}
    for label, maximize in (("minimum", False), ("maximum", True)):
        for start in starts:
            point, value, success = optimize(discovery, start, maximize)
            if success and np.isfinite(value):
                raw[label].append((point, value))

    output_families = {}
    nearest = {}
    for label, maximize in (("minimum", False), ("maximum", True)):
        # First group by the stable objective levels.  This collapses many
        # coordinate copies caused by PMNS boundary degeneracies.
        levels: dict[float, list[np.ndarray]] = defaultdict(list)
        for point, value in raw[label]:
            levels[round(value, 5)].append(point)

        families = []
        candidates_for_nearest = []
        for level, points in sorted(levels.items()):
            if len(points) < 2:
                continue

            # Keep the member closest to the experimental point as the family
            # representative; then refine it using the denser L/E grid.
            scored = []
            for point in points:
                flat = delta_is_flat(discovery, point)
                angle_d, four_d = distances(point, experimental, flat)
                scored.append((four_d, angle_d, point, flat))
            _, _, seed_point, _ = min(scored, key=lambda x: x[0])
            refined_point, refined_value, success = optimize(refined, seed_point, maximize)
            if not validates_local_extremum(
                refined,
                refined_point,
                refined_value,
                maximize,
                seed=17000 + len(families),
            ):
                continue
            flat = delta_is_flat(refined, refined_point)
            if flat:
                refined_point[3] = experimental[3]
            angle_d, four_d = distances(refined_point, experimental, flat)

            family = {
                "value_level_discovery": level,
                "value_refined": refined_value,
                "representative_point": refined_point.tolist(),
                "basin_hits": len(points),
                "delta_flat": flat,
                "angle_distance_deg": angle_d,
                "four_parameter_distance_deg": four_d,
                "refinement_success": success,
            }
            families.append(family)
            candidates_for_nearest.append(family)

        families.sort(key=lambda x: x["value_refined"])
        output_families[label] = families
        nearest[label] = {
            "by_mixing_angles": min(
                candidates_for_nearest,
                key=lambda x: x["angle_distance_deg"],
            ),
            "by_all_four_parameters": min(
                candidates_for_nearest,
                key=lambda x: x["four_parameter_distance_deg"],
            ),
        }

    return {
        "ordering": ordering,
        "domain_deg": BOUNDS.tolist(),
        "experimental_point": experimental.tolist(),
        "experimental_value": refined(experimental),
        "starts_per_optimization_direction": len(starts),
        "discovery_steps": discovery_steps,
        "refine_steps": refine_steps,
        "completeness_disclaimer": (
            "All repeatedly discovered numerical extremum levels in this multistart scan; "
            "not an analytic proof that no additional small-basin extrema exist."
        ),
        "families": output_families,
        "nearest_extremum_family": nearest,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--power", type=int, default=10, help="Use 2**power Sobol starts per direction")
    parser.add_argument("--discovery-steps", type=int, default=1201)
    parser.add_argument("--refine-steps", type=int, default=4801)
    parser.add_argument("--output", type=Path, default=Path("note_outputs/mode_nonlocal_extrema.json"))
    args = parser.parse_args()
    results = [
        catalogue(ordering, args.power, args.discovery_steps, args.refine_steps)
        for ordering in ("NO", "IO")
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
