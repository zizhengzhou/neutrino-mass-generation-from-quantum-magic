"""Calibrate the angle-only selector on the phase-Haar qutrit catalogue.

The selector uses only the three PMNS mixing angles.  CP phases are inspected
only after a catalogue family has been selected.  The reported Monte Carlo
fractions are Voronoi-cell occupancies under explicitly stated reference
measures; they are not experimental likelihoods or p-values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parent
CATALOGUE_PATH = ROOT / "note_outputs" / "phase_averaged_landscape_catalogue.json"
NUFIT_PATH = ROOT / "references" / "nufit_61_parameters.json"
DEFAULT_OUTPUT = ROOT / "note_outputs" / "phase_hair_angle_selector_calibration.json"
DEFAULT_REPORT = ROOT.parent / "GPD" / "analysis" / "phase-hair-angle-selector-calibration.md"

DEFAULT_SAMPLES = 1_000_000
DEFAULT_SEED = 20260826
DEFAULT_CHUNK_SIZE = 50_000
WILSON_Z_95 = 1.959963984540054

NO_PHASE_DEG = 212.0
IO_PHASE_DEG = 274.0
NO_DISTANCE_MAX_DEG = 3.959457
IO_DISTANCE_MIN_DEG = 58.040543
NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG = np.array([0.0, 0.03, 4.61], dtype=float)

# This angle-only reference predates the NuFIT 6.1 CP comparison.  Its phase
# coordinate is deliberately absent.
HISTORICAL_ANGLE_ANCHOR_DEG = np.array([33.41, 8.58, 49.10], dtype=float)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def periodic_distance_deg(first: float, second: float) -> float:
    """Shortest distance on a 360-degree circle."""
    return float(abs((float(first) - float(second) + 180.0) % 360.0 - 180.0))


def wilson_interval(hits: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial fraction."""
    if total <= 0:
        raise ValueError("total must be positive")
    fraction = hits / total
    denominator = 1.0 + WILSON_Z_95**2 / total
    center = (fraction + WILSON_Z_95**2 / (2.0 * total)) / denominator
    half_width = (
        WILSON_Z_95
        * np.sqrt(
            fraction * (1.0 - fraction) / total
            + WILSON_Z_95**2 / (4.0 * total**2)
        )
        / denominator
    )
    return float(center - half_width), float(center + half_width)


def unique_rows(rows: np.ndarray, tolerance: float = 1.0e-9) -> np.ndarray:
    """Deduplicate a short coordinate list without losing catalogue order."""
    unique: list[np.ndarray] = []
    for row in np.asarray(rows, dtype=float):
        if not any(np.linalg.norm(row - existing) <= tolerance for existing in unique):
            unique.append(row.copy())
    return np.asarray(unique, dtype=float)


def prepare_families(catalogue: dict) -> list[dict]:
    """Keep the catalogue's strict angle-selector candidates and full orbits."""
    angle_only = catalogue.get("angle_only_selection")
    if not angle_only:
        raise ValueError("catalogue has no authoritative angle_only_selection section")
    reference_entries = angle_only.get("references", {})
    ranking_sets = []
    for label, entry in reference_entries.items():
        ranking = entry.get("ranking", [])
        if not ranking:
            raise ValueError(f"angle-only reference {label} has no ranking")
        ranking_sets.append(
            (label, {int(row["family_index"]) for row in ranking})
        )
    if not ranking_sets:
        raise ValueError("angle_only_selection has no reference rankings")
    strict_indices = ranking_sets[0][1]
    for label, indices in ranking_sets[1:]:
        if indices != strict_indices:
            raise ValueError(
                f"strict family-index set differs for angle-only reference {label}"
            )
    expected_count = int(angle_only["validated_interior_qutrit_maximum_count"])
    if len(strict_indices) != expected_count:
        raise ValueError(
            f"strict index count {len(strict_indices)} != declared {expected_count}"
        )
    selected = [
        family
        for family in catalogue["families"]["qutrit"]
        if family["type"] == "maximum"
        and int(family["family_index"]) in strict_indices
    ]
    selected.sort(key=lambda family: int(family["family_index"]))
    if len(selected) != expected_count:
        raise ValueError(
            f"resolved {len(selected)} strict families, expected {expected_count}"
        )
    families: list[dict] = []
    for family in selected:
        if family["type"] != "maximum" or not bool(family["interior_chart_point"]):
            raise ValueError(
                f"strict family {family['family_index']} is not an interior maximum"
            )
        if not bool(family.get("derivatives", {}).get("negative_definite", False)):
            raise ValueError(
                f"strict family {family['family_index']} failed the Hessian gate"
            )
        full_orbit = np.asarray(family["orbit_points_deg"], dtype=float)
        if full_orbit.ndim != 2 or full_orbit.shape[1] != 4:
            raise ValueError(f"invalid orbit for family {family['family_index']}")
        angle_orbit = unique_rows(full_orbit[:, :3])
        phase_orbit = sorted({round(float(value % 360.0), 12) for value in full_orbit[:, 3]})
        distance_no = min(periodic_distance_deg(value, NO_PHASE_DEG) for value in phase_orbit)
        distance_io = min(periodic_distance_deg(value, IO_PHASE_DEG) for value in phase_orbit)
        families.append(
            {
                "family_index": int(family["family_index"]),
                "value": float(family["value"]),
                "representative_point_deg": [
                    float(value) for value in family["representative_point_deg"]
                ],
                "full_orbit_points_deg": full_orbit.tolist(),
                "angle_orbit_points_deg": angle_orbit.tolist(),
                "phase_orbit_deg": phase_orbit,
                "phase_distance_to_NO_212_deg": distance_no,
                "phase_distance_to_IO_274_deg": distance_io,
                "passes_phase_contrast_thresholds": bool(
                    distance_no <= NO_DISTANCE_MAX_DEG
                    and distance_io >= IO_DISTANCE_MIN_DEG
                ),
                "negative_definite_hessian": bool(
                    family.get("derivatives", {}).get("negative_definite", False)
                ),
            }
        )
    if not families:
        raise ValueError("catalogue contains no interior qutrit maximum families")
    return families


def draw_uniform_degrees(rng: np.random.Generator, size: int) -> np.ndarray:
    """Independent uniform angles on the standard [0,90 deg]^3 chart."""
    return rng.uniform(0.0, 90.0, size=(size, 3))


def draw_haar_u3_angles(rng: np.random.Generator, size: int) -> np.ndarray:
    """Draw PMNS angles from the Haar U(3) measure after phase integration.

    In the standard chart the relevant factor is
        d(sin^2 theta12) d(sin^2 theta23) d(cos^4 theta13).
    Thus the three displayed transformed variables are independent U(0,1).
    """
    unit = rng.random((size, 3))
    theta12 = np.rad2deg(np.arcsin(np.sqrt(unit[:, 0])))
    theta23 = np.rad2deg(np.arcsin(np.sqrt(unit[:, 1])))
    theta13 = np.rad2deg(np.arccos(unit[:, 2] ** 0.25))
    return np.column_stack((theta12, theta13, theta23))


def euclidean_family_distances_squared(
    references: np.ndarray, families: list[dict]
) -> np.ndarray:
    """Minimum squared angle distance to each family's complete orbit."""
    distances = np.empty((len(references), len(families)), dtype=float)
    for column, family in enumerate(families):
        family_distance = np.full(len(references), np.inf, dtype=float)
        for point in np.asarray(family["angle_orbit_points_deg"], dtype=float):
            difference = references - point
            candidate = np.einsum("ij,ij->i", difference, difference)
            np.minimum(family_distance, candidate, out=family_distance)
        distances[:, column] = family_distance
    return distances


def select_family_positions(references: np.ndarray, families: list[dict]) -> np.ndarray:
    """Return zero-based family-list positions under the frozen selector."""
    return np.argmin(euclidean_family_distances_squared(references, families), axis=1)


def calibrate_measure(
    name: str,
    sampler: Callable[[np.random.Generator, int], np.ndarray],
    families: list[dict],
    samples: int,
    seed: int,
    chunk_size: int,
) -> dict:
    """Estimate selector-cell occupancies for one fixed reference measure."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(families), dtype=np.int64)
    angle_sum = np.zeros(3, dtype=float)
    angle_square_sum = np.zeros(3, dtype=float)
    processed = 0
    while processed < samples:
        current = min(chunk_size, samples - processed)
        references = sampler(rng, current)
        nearest = select_family_positions(references, families)
        counts += np.bincount(nearest, minlength=len(families))
        angle_sum += np.sum(references, axis=0)
        angle_square_sum += np.sum(references**2, axis=0)
        processed += current

    event_mask = np.asarray(
        [family["passes_phase_contrast_thresholds"] for family in families], dtype=bool
    )
    event_hits = int(np.sum(counts[event_mask]))
    interval = wilson_interval(event_hits, samples)
    means = angle_sum / samples
    variances = np.maximum(angle_square_sum / samples - means**2, 0.0)
    return {
        "name": name,
        "seed": seed,
        "samples": samples,
        "reference_angle_mean_deg": means.tolist(),
        "reference_angle_std_deg": np.sqrt(variances).tolist(),
        "phase_contrast_event": {
            "criterion": (
                f"selected-family d_NO <= {NO_DISTANCE_MAX_DEG:.6f} deg and "
                f"d_IO >= {IO_DISTANCE_MIN_DEG:.6f} deg"
            ),
            "hits": event_hits,
            "fraction": event_hits / samples,
            "wilson_95_interval": list(interval),
        },
        "family_selection": [
            {
                "family_index": family["family_index"],
                "count": int(count),
                "fraction": float(count / samples),
                "selected_reference_phase_distances_deg": {
                    "NO_212": family["phase_distance_to_NO_212_deg"],
                    "IO_274": family["phase_distance_to_IO_274_deg"],
                },
                "passes_phase_contrast_thresholds": family[
                    "passes_phase_contrast_thresholds"
                ],
            }
            for family, count in zip(families, counts)
        ],
        "count_check": int(np.sum(counts)),
    }


def fraction_record(hits: int, total: int) -> dict:
    interval = wilson_interval(hits, total)
    return {
        "hits": int(hits),
        "total": int(total),
        "fraction": float(hits / total),
        "wilson_95_interval": list(interval),
    }


def calibrate_translated_pairs(
    name: str,
    sampler: Callable[[np.random.Generator, int], np.ndarray],
    families: list[dict],
    samples: int,
    seed: int,
    chunk_size: int,
    displacement_deg: np.ndarray,
) -> dict:
    """Calibrate two references separated by a fixed angle displacement."""
    rng = np.random.default_rng(seed)
    pair_counts = np.zeros((len(families), len(families)), dtype=np.int64)
    retained = 0
    processed = 0
    while processed < samples:
        current = min(chunk_size, samples - processed)
        first = sampler(rng, current)
        second = first + displacement_deg
        valid = np.all((second >= 0.0) & (second <= 90.0), axis=1)
        first = first[valid]
        second = second[valid]
        first_selected = select_family_positions(first, families)
        second_selected = select_family_positions(second, families)
        np.add.at(pair_counts, (first_selected, second_selected), 1)
        retained += len(first)
        processed += current
    if retained < 100_000:
        raise ValueError(f"translated-pair calibration retained only {retained} pairs")
    return pair_calibration_record(
        name=name,
        families=families,
        pair_counts=pair_counts,
        drawn=samples,
        retained=retained,
        seeds={"first_reference": seed},
        construction=(
            "second_reference = first_reference + displacement; pairs outside the "
            "standard [0,90 deg]^3 chart are discarded"
        ),
        displacement_deg=displacement_deg,
    )


def calibrate_independent_pairs(
    name: str,
    sampler: Callable[[np.random.Generator, int], np.ndarray],
    families: list[dict],
    samples: int,
    first_seed: int,
    second_seed: int,
    chunk_size: int,
) -> dict:
    """Calibrate two independently drawn angle references."""
    first_rng = np.random.default_rng(first_seed)
    second_rng = np.random.default_rng(second_seed)
    pair_counts = np.zeros((len(families), len(families)), dtype=np.int64)
    processed = 0
    while processed < samples:
        current = min(chunk_size, samples - processed)
        first = sampler(first_rng, current)
        second = sampler(second_rng, current)
        first_selected = select_family_positions(first, families)
        second_selected = select_family_positions(second, families)
        np.add.at(pair_counts, (first_selected, second_selected), 1)
        processed += current
    return pair_calibration_record(
        name=name,
        families=families,
        pair_counts=pair_counts,
        drawn=samples,
        retained=samples,
        seeds={"first_reference": first_seed, "second_reference": second_seed},
        construction="two independent references from the same stated angle measure",
        displacement_deg=None,
    )


def pair_calibration_record(
    name: str,
    families: list[dict],
    pair_counts: np.ndarray,
    drawn: int,
    retained: int,
    seeds: dict,
    construction: str,
    displacement_deg: np.ndarray | None,
) -> dict:
    """Summarize a pair-selection matrix with fixed family phase labels."""
    diagonal = np.diag(pair_counts)
    event_mask = np.asarray(
        [family["passes_phase_contrast_thresholds"] for family in families], dtype=bool
    )
    same_family_hits = int(np.sum(diagonal))
    joint_hits = int(np.sum(diagonal[event_mask]))
    return {
        "name": name,
        "construction": construction,
        "displacement_deg": (
            displacement_deg.tolist() if displacement_deg is not None else None
        ),
        "seeds": seeds,
        "drawn_first_references": int(drawn),
        "retained_valid_pairs": int(retained),
        "retained_fraction": float(retained / drawn),
        "same_family": fraction_record(same_family_hits, retained),
        "same_family_and_phase_contrast": fraction_record(joint_hits, retained),
        "phase_contrast_given_same_family": fraction_record(
            joint_hits, same_family_hits
        ),
        "same_family_breakdown": [
            {
                "family_index": family["family_index"],
                "count": int(count),
                "fraction_of_valid_pairs": float(count / retained),
                "passes_phase_contrast_thresholds": family[
                    "passes_phase_contrast_thresholds"
                ],
            }
            for family, count in zip(families, diagonal)
        ],
        "pair_count_matrix_family_order": [
            family["family_index"] for family in families
        ],
        "pair_count_matrix": pair_counts.tolist(),
        "count_check": int(np.sum(pair_counts)),
    }


def one_sigma_scales(nufit: dict) -> dict:
    """Return ordering-specific asymmetric and common symmetric angle scales."""
    result: dict[str, dict] = {}
    symmetric = []
    for ordering in ("NO", "IO"):
        values = nufit["orderings"][ordering]
        reference = np.asarray(values["best_fit"][:3], dtype=float)
        intervals = np.asarray(values["one_sigma"][:3], dtype=float)
        lower = reference - intervals[:, 0]
        upper = intervals[:, 1] - reference
        if np.any(lower <= 0.0) or np.any(upper <= 0.0):
            raise ValueError(f"invalid one-sigma interval for {ordering}")
        result[ordering] = {
            "lower": lower,
            "upper": upper,
            "symmetric_half_width": (intervals[:, 1] - intervals[:, 0]) / 2.0,
        }
        symmetric.append(result[ordering]["symmetric_half_width"])
    result["common_symmetric"] = {"scale": np.mean(symmetric, axis=0)}
    return result


def orbit_metric_distance(
    reference: np.ndarray,
    orbit: np.ndarray,
    metric: dict,
) -> tuple[float, np.ndarray]:
    """Return a family's minimum distance and the attaining angle-orbit point."""
    difference = orbit - reference
    if metric["kind"] == "euclidean_degrees":
        normalized = difference
    elif metric["kind"] == "asymmetric_one_sigma":
        scale = np.where(difference < 0.0, metric["lower"], metric["upper"])
        normalized = difference / scale
    elif metric["kind"] == "symmetric_one_sigma":
        normalized = difference / metric["scale"]
    else:
        raise ValueError(f"unknown metric: {metric['kind']}")
    distances = np.linalg.norm(normalized, axis=1)
    nearest = int(np.argmin(distances))
    return float(distances[nearest]), orbit[nearest]


def rank_reference(
    reference: np.ndarray,
    families: list[dict],
    metric: dict,
) -> dict:
    ranking = []
    for family in families:
        distance, point = orbit_metric_distance(
            reference,
            np.asarray(family["angle_orbit_points_deg"], dtype=float),
            metric,
        )
        ranking.append(
            {
                "family_index": family["family_index"],
                "distance": distance,
                "nearest_angle_orbit_point_deg": point.tolist(),
            }
        )
    ranking.sort(key=lambda row: (row["distance"], row["family_index"]))
    return {
        "metric": metric["label"],
        "selected": ranking[0],
        "runner_up": ranking[1],
        "runner_up_to_selected_distance_ratio": (
            ranking[1]["distance"] / ranking[0]["distance"]
            if ranking[0]["distance"] > 0.0
            else None
        ),
    }


def experimental_selector_checks(
    families: list[dict], nufit: dict
) -> tuple[dict, dict]:
    scales = one_sigma_scales(nufit)
    common_metric = {
        "kind": "symmetric_one_sigma",
        "label": "common symmetric NuFIT 1sigma angle scale",
        "scale": scales["common_symmetric"]["scale"],
    }
    euclidean_metric = {
        "kind": "euclidean_degrees",
        "label": "Euclidean degrees",
    }
    references: dict[str, dict] = {}
    for ordering in ("NO", "IO"):
        reference = np.asarray(nufit["orderings"][ordering]["best_fit"][:3], dtype=float)
        ordering_metric = {
            "kind": "asymmetric_one_sigma",
            "label": f"{ordering} asymmetric NuFIT 1sigma angle scale",
            "lower": scales[ordering]["lower"],
            "upper": scales[ordering]["upper"],
        }
        references[f"NuFIT_6.1_{ordering}"] = {
            "reference_point_deg": reference.tolist(),
            "delta_used_in_selection": False,
            "rankings": [
                rank_reference(reference, families, euclidean_metric),
                rank_reference(reference, families, ordering_metric),
                rank_reference(reference, families, common_metric),
            ],
        }
    references["historical_angle_anchor"] = {
        "reference_point_deg": HISTORICAL_ANGLE_ANCHOR_DEG.tolist(),
        "delta_used_in_selection": False,
        "rankings": [
            rank_reference(HISTORICAL_ANGLE_ANCHOR_DEG, families, euclidean_metric),
            rank_reference(HISTORICAL_ANGLE_ANCHOR_DEG, families, common_metric),
        ],
    }

    euclidean_selected = {
        label: entry["rankings"][0]["selected"]["family_index"]
        for label, entry in references.items()
    }
    no_family = euclidean_selected["NuFIT_6.1_NO"]
    io_family = euclidean_selected["NuFIT_6.1_IO"]
    all_metric_selections = [
        ranking["selected"]["family_index"]
        for entry in references.values()
        for ranking in entry["rankings"]
    ]
    summary = {
        "NO_and_IO_select_same_family_in_euclidean_degrees": no_family == io_family,
        "shared_experimental_family_index": no_family if no_family == io_family else None,
        "historical_anchor_selects_shared_experimental_family": bool(
            no_family == io_family == euclidean_selected["historical_angle_anchor"]
        ),
        "all_reported_metric_variants_select_shared_experimental_family": bool(
            no_family == io_family and all(index == no_family for index in all_metric_selections)
        ),
        "euclidean_selected_family_indices": euclidean_selected,
    }
    scale_record = {
        "NO_asymmetric_lower_deg": scales["NO"]["lower"].tolist(),
        "NO_asymmetric_upper_deg": scales["NO"]["upper"].tolist(),
        "IO_asymmetric_lower_deg": scales["IO"]["lower"].tolist(),
        "IO_asymmetric_upper_deg": scales["IO"]["upper"].tolist(),
        "common_symmetric_deg": scales["common_symmetric"]["scale"].tolist(),
    }
    return {"summary": summary, "references": references}, scale_record


def report_text(result: dict) -> str:
    measures = result["reference_measures"]
    pair_calibrations = result["pair_calibrations"]
    checks = result["experimental_selector_checks"]
    shared_index = checks["summary"]["shared_experimental_family_index"]
    shared_family = next(
        (
            family
            for family in result["families"]
            if family["family_index"] == shared_index
        ),
        None,
    )
    passing_indices = [
        family["family_index"]
        for family in result["families"]
        if family["passes_phase_contrast_thresholds"]
    ]
    lines = [
        "# Phase-Haar angle-selector calibration",
        "",
        "## Scope",
        "",
        f"The input catalogue contains {result['family_count']} validated interior qutrit "
        "maximum families after the strict Hessian gate. "
        "For each three-angle reference, the selector minimizes Euclidean distance over every "
        "angle projection of each family's complete catalogue symmetry orbit. The CP phase is "
        "not read until after the family is selected.",
        "",
        "The Monte Carlo fractions below are measures of the selector's Voronoi cells under the "
        "stated reference distributions. They are neither experimental likelihoods nor p-values.",
        "",
        "## Reference measures",
        "",
        "1. **Independent uniform degrees:** "
        "$\\theta_{12},\\theta_{13},\\theta_{23}\\sim U(0,90^\\circ)$ independently.",
        "2. **Haar $U(3)$ angles:** after integrating the unphysical phases and the CP phase, "
        "the standard-chart factor is "
        "$d(\\sin^2\\theta_{12})\\,d(\\sin^2\\theta_{23})\\,d(\\cos^4\\theta_{13})$. "
        "We therefore draw independent $x_{12},x_{23},y_{13}\\sim U(0,1)$ and set "
        "$\\theta_{12}=\\arcsin\\sqrt{x_{12}}$, "
        "$\\theta_{23}=\\arcsin\\sqrt{x_{23}}$, and "
        "$\\theta_{13}=\\arccos(y_{13}^{1/4})$.",
        "",
        f"Each measure uses {result['samples_per_measure']:,} references. The base seed is "
        f"`{result['base_seed']}`; independent streams use the seeds recorded in the JSON.",
        "",
        "## Threshold result",
        "",
        "The post-selection event is "
        f"$d_{{\\rm NO}}\\le {NO_DISTANCE_MAX_DEG:.6f}^\\circ$ and "
        f"$d_{{\\rm IO}}\\ge {IO_DISTANCE_MIN_DEG:.6f}^\\circ$, where each phase distance is "
        "minimized over the selected family's complete phase orbit.",
        "",
        "| Reference measure | Hits | Fraction | Wilson 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for key in ("uniform_degrees", "haar_u3"):
        entry = measures[key]["phase_contrast_event"]
        lines.append(
            f"| {measures[key]['name']} | {entry['hits']:,}/{measures[key]['samples']:,} | "
            f"{entry['fraction']:.6f} | "
            f"[{entry['wilson_95_interval'][0]:.6f}, {entry['wilson_95_interval'][1]:.6f}] |"
        )
    lines.extend(
        [
            "",
            f"The threshold is satisfied by catalogue families `{passing_indices}`, not by "
            "family 12 alone. The reported hit count is the sum of their selected-reference "
            "counts. Since phase distances are fixed at family level, the JSON stores the "
            "per-reference outcomes without loss as selected-family counts paired with each "
            "family's two phase distances.",
            "",
            "## Correlated-pair calibration",
            "",
            "The observed NuFIT angle displacement is "
            "$\\Delta_{\\rm NO\\to IO}=(0,0.03,4.61)^\\circ$. For each first reference we "
            "form a second reference at the translated point and retain the pair only when both "
            "points remain in the standard chart. The joint event requires the two references "
            "to select the same family and that family to pass the phase-distance thresholds. "
            "The same-family fraction is shown separately as the pairing baseline.",
            "",
            "Two sensitivity designs accompany the observed displacement: the reversed "
            "$-\\Delta$ translation and two independent references from the same measure.",
            "",
            "| Pair design | Reference measure | Retained / drawn | Same family (95% Wilson) | Same family + phase contrast (95% Wilson) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    design_labels = {
        "observed_NO_to_IO_displacement": "+Delta (NO to IO)",
        "reverse_IO_to_NO_displacement": "-Delta (IO to NO)",
        "independent_pairs": "independent pair",
    }
    for design_key in (
        "observed_NO_to_IO_displacement",
        "reverse_IO_to_NO_displacement",
        "independent_pairs",
    ):
        for measure_key in ("uniform_degrees", "haar_u3"):
            entry = pair_calibrations[design_key][measure_key]
            same = entry["same_family"]
            joint = entry["same_family_and_phase_contrast"]
            lines.append(
                f"| {design_labels[design_key]} | {measures[measure_key]['name']} | "
                f"{entry['retained_valid_pairs']:,}/{entry['drawn_first_references']:,} | "
                f"{same['fraction']:.6f} "
                f"[{same['wilson_95_interval'][0]:.6f}, {same['wilson_95_interval'][1]:.6f}] | "
                f"{joint['fraction']:.6f} "
                f"[{joint['wilson_95_interval'][0]:.6f}, {joint['wilson_95_interval'][1]:.6f}] |"
            )
    lines.extend(
        [
            "",
            "These pair fractions use valid-pair counts as their denominators. They quantify "
            "the frozen selector under the stated pair constructions and have no experimental "
            "significance interpretation.",
            "",
            "## Experimental angle references",
            "",
            f"The NuFIT 6.1 NO and IO angle triplets select the same family in Euclidean degrees: "
            f"**{checks['summary']['NO_and_IO_select_same_family_in_euclidean_degrees']}** "
            f"(family `{shared_index}`). The historical angle-only anchor also selects it: "
            f"**{checks['summary']['historical_anchor_selects_shared_experimental_family']}**.",
            "",
            "In the unscaled angle metric, the shared family is closer to the IO triplet "
            f"({checks['references']['NuFIT_6.1_IO']['rankings'][0]['selected']['distance']:.3f} "
            "degrees) than to the NO triplet "
            f"({checks['references']['NuFIT_6.1_NO']['rankings'][0]['selected']['distance']:.3f} "
            "degrees). Thus the angle selector identifies a common branch but does not itself "
            "prefer NO; the NO/IO contrast arises only in the withheld CP coordinate.",
            "",
            "For ordering $O$, the asymmetric standardized metric is "
            "$d_{\\sigma,O}^2=\\min_{\\rm orbit}\\sum_i"
            "[(\\theta_i-\\theta_i^{\\rm ref})/\\sigma_{O,i}^{\\pm}]^2$, "
            "using the lower or upper marginal NuFIT 1-sigma half-width according to the sign "
            "of the displacement. The common metric uses the mean symmetric half-widths, "
            f"`{result['one_sigma_metric_scales']['common_symmetric_deg']}` degrees. "
            "These rescalings test the family ranking only; marginal intervals are not a "
            "covariance matrix. Standardized distances in the table are dimensionless.",
            "",
            "| Reference | Metric | Selected family | Distance | Runner-up family | Runner-up distance |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label, entry in checks["references"].items():
        for ranking in entry["rankings"]:
            lines.append(
                f"| {label} | {ranking['metric']} | "
                f"{ranking['selected']['family_index']} | {ranking['selected']['distance']:.6f} | "
                f"{ranking['runner_up']['family_index']} | {ranking['runner_up']['distance']:.6f} |"
            )
    if shared_family is not None:
        lines.extend(
            [
                "",
                f"Family `{shared_index}` has phase orbit "
                f"`{shared_family['phase_orbit_deg']}` degrees, with "
                f"$d_{{\\rm NO}}={shared_family['phase_distance_to_NO_212_deg']:.6f}^\\circ$ "
                f"and $d_{{\\rm IO}}={shared_family['phase_distance_to_IO_274_deg']:.6f}^\\circ$ "
                "at the production catalogue resolution.",
            ]
        )
    lines.extend(
        [
            "",
            "## Family selection shares",
            "",
            "| Family | $d_{\\rm NO}$ | $d_{\\rm IO}$ | Uniform degrees | Haar U(3) | Passes thresholds |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    uniform_by_family = {
        row["family_index"]: row for row in measures["uniform_degrees"]["family_selection"]
    }
    haar_by_family = {
        row["family_index"]: row for row in measures["haar_u3"]["family_selection"]
    }
    for family in result["families"]:
        index = family["family_index"]
        lines.append(
            f"| {index} | {family['phase_distance_to_NO_212_deg']:.6f} | "
            f"{family['phase_distance_to_IO_274_deg']:.6f} | "
            f"{uniform_by_family[index]['fraction']:.6f} | "
            f"{haar_by_family[index]['fraction']:.6f} | "
            f"{'yes' if family['passes_phase_contrast_thresholds'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            result["interpretation"],
            "",
            "The conclusion is conditional on the finite production catalogue, its stated "
            "symmetry identification, the angle-only nearest-family rule, and the two explicit "
            "reference measures. It does not assign probabilities to the measured PMNS parameters.",
            "",
            "## Reproducibility",
            "",
            f"- Catalogue SHA-256: `{result['catalogue_sha256']}`",
            f"- NuFIT input SHA-256: `{result['nufit_input_sha256']}`",
            f"- Sample count check: uniform `{measures['uniform_degrees']['count_check']}`, "
            f"Haar `{measures['haar_u3']['count_check']}`.",
            "",
            "## > Next Up",
            "",
            "- Use the measured occupancies only with their explicit reference measures.",
            "- Keep the CP phase withheld from any future modification of the branch selector.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE_PATH)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.n_samples < 100_000:
        raise ValueError("n-samples must be at least 100000")
    if args.chunk_size <= 0:
        raise ValueError("chunk-size must be positive")
    if not args.catalogue.exists():
        raise FileNotFoundError(f"production catalogue not found: {args.catalogue}")

    catalogue = json.loads(args.catalogue.read_text(encoding="utf-8"))
    nufit = json.loads(NUFIT_PATH.read_text(encoding="utf-8"))
    families = prepare_families(catalogue)
    experimental_checks, scale_record = experimental_selector_checks(families, nufit)

    measures = {
        "uniform_degrees": calibrate_measure(
            "independent uniform degrees",
            draw_uniform_degrees,
            families,
            args.n_samples,
            args.seed,
            args.chunk_size,
        ),
        "haar_u3": calibrate_measure(
            "Haar U(3) PMNS-angle measure",
            draw_haar_u3_angles,
            families,
            args.n_samples,
            args.seed + 1,
            args.chunk_size,
        ),
    }
    pair_calibrations = {
        "observed_NO_to_IO_displacement": {
            "displacement_deg": NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG.tolist(),
            "uniform_degrees": calibrate_translated_pairs(
                "+Delta pair under independent uniform degrees",
                draw_uniform_degrees,
                families,
                args.n_samples,
                args.seed + 100,
                args.chunk_size,
                NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG,
            ),
            "haar_u3": calibrate_translated_pairs(
                "+Delta pair under Haar U(3) angles",
                draw_haar_u3_angles,
                families,
                args.n_samples,
                args.seed + 101,
                args.chunk_size,
                NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG,
            ),
        },
        "reverse_IO_to_NO_displacement": {
            "displacement_deg": (-NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG).tolist(),
            "uniform_degrees": calibrate_translated_pairs(
                "-Delta pair under independent uniform degrees",
                draw_uniform_degrees,
                families,
                args.n_samples,
                args.seed + 200,
                args.chunk_size,
                -NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG,
            ),
            "haar_u3": calibrate_translated_pairs(
                "-Delta pair under Haar U(3) angles",
                draw_haar_u3_angles,
                families,
                args.n_samples,
                args.seed + 201,
                args.chunk_size,
                -NUFIT_NO_TO_IO_ANGLE_DISPLACEMENT_DEG,
            ),
        },
        "independent_pairs": {
            "displacement_deg": None,
            "uniform_degrees": calibrate_independent_pairs(
                "independent pair under independent uniform degrees",
                draw_uniform_degrees,
                families,
                args.n_samples,
                args.seed + 300,
                args.seed + 400,
                args.chunk_size,
            ),
            "haar_u3": calibrate_independent_pairs(
                "independent pair under Haar U(3) angles",
                draw_haar_u3_angles,
                families,
                args.n_samples,
                args.seed + 301,
                args.seed + 401,
                args.chunk_size,
            ),
        },
    }
    fractions = [
        measures[key]["phase_contrast_event"]["fraction"]
        for key in ("uniform_degrees", "haar_u3")
    ]
    observed_pair_same = [
        pair_calibrations["observed_NO_to_IO_displacement"][key]["same_family"][
            "fraction"
        ]
        for key in ("uniform_degrees", "haar_u3")
    ]
    observed_pair_joint = [
        pair_calibrations["observed_NO_to_IO_displacement"][key][
            "same_family_and_phase_contrast"
        ]["fraction"]
        for key in ("uniform_degrees", "haar_u3")
    ]
    if max(fractions) < 0.01:
        interpretation = (
            "The phase-contrast event occupies less than 1% of the angle-reference domain "
            "under both specified measures. This supports calling the selector outcome a low-"
            "occupancy geometric feature within this catalogue, without a statistical-"
            "significance interpretation."
        )
    else:
        interpretation = (
            f"The event occupies {fractions[0]:.1%} under independent uniform angles and "
            f"{fractions[1]:.1%} under the Haar U(3) angle measure. An outcome selected for "
            "roughly one reference in four is not a low-occupancy feature under either measure. "
            f"For the observed NO-to-IO displacement, the same-family baselines are "
            f"{observed_pair_same[0]:.1%} and {observed_pair_same[1]:.1%}, while the joint "
            f"phase-contrast fractions are {observed_pair_joint[0]:.1%} and "
            f"{observed_pair_joint[1]:.1%}. The pair calibration therefore also does not "
            "support a rarity claim."
        )

    result = {
        "schema_version": 1,
        "description": (
            "Angle-only nearest-family calibration on the phase-Haar qutrit maximum catalogue."
        ),
        "statistical_interpretation": (
            "Monte Carlo Voronoi-cell occupancies under stated reference measures; neither "
            "experimental likelihoods nor p-values."
        ),
        "catalogue_path": str(args.catalogue),
        "catalogue_sha256": sha256(args.catalogue),
        "nufit_input_path": str(NUFIT_PATH),
        "nufit_input_sha256": sha256(NUFIT_PATH),
        "catalogue_scope": catalogue.get("scope", {}),
        "family_filter": (
            "Family indices in every frozen catalogue angle_only_selection reference ranking; "
            "each must be an interior maximum with a negative-definite Hessian."
        ),
        "family_count": len(families),
        "selector": (
            "Minimize Euclidean three-angle distance over every angle projection of each "
            "family's complete qutrit symmetry orbit; delta_CP is excluded."
        ),
        "tie_policy": "smallest catalogue family_index (ties have measure zero)",
        "phase_targets_deg": {"NO": NO_PHASE_DEG, "IO": IO_PHASE_DEG},
        "phase_contrast_thresholds_deg": {
            "NO_maximum": NO_DISTANCE_MAX_DEG,
            "IO_minimum": IO_DISTANCE_MIN_DEG,
        },
        "per_reference_recording": (
            "Streamed lossless aggregation by selected family: every reference assigned to a "
            "family has that family's recorded NO/IO phase distances. Raw angle triples are not "
            "retained."
        ),
        "reference_measure_definitions": {
            "uniform_degrees": (
                "theta12, theta13, theta23 independently uniform on [0,90] degrees"
            ),
            "haar_u3": {
                "factorized_measure": (
                    "d(sin^2 theta12) d(sin^2 theta23) d(cos^4 theta13)"
                ),
                "sampling_variables": [
                    "x12 = sin^2(theta12) ~ Uniform(0,1)",
                    "x23 = sin^2(theta23) ~ Uniform(0,1)",
                    "y13 = cos^4(theta13) ~ Uniform(0,1)",
                ],
                "inverse_map": [
                    "theta12 = asin(sqrt(x12))",
                    "theta23 = asin(sqrt(x23))",
                    "theta13 = acos(y13^(1/4))",
                ],
                "phase_handling": (
                    "delta_CP and the unphysical phases are integrated out and are not sampled "
                    "because the selector is angle-only"
                ),
            },
        },
        "base_seed": args.seed,
        "samples_per_measure": args.n_samples,
        "chunk_size": args.chunk_size,
        "families": families,
        "reference_measures": measures,
        "pair_calibrations": pair_calibrations,
        "one_sigma_metric_scales": scale_record,
        "experimental_selector_checks": experimental_checks,
        "interpretation": interpretation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.report.write_text(report_text(result), encoding="utf-8")

    print(
        json.dumps(
            {
                "family_count": len(families),
                "shared_experimental_family": experimental_checks["summary"],
                "uniform_degrees_event": measures["uniform_degrees"][
                    "phase_contrast_event"
                ],
                "haar_u3_event": measures["haar_u3"]["phase_contrast_event"],
                "interpretation": interpretation,
                "output": str(args.output),
                "report": str(args.report),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
