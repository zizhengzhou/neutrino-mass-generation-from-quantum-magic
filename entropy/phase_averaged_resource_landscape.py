"""Independent propagation-phase averages for neutrino resource diagnostics.

The propagation phases phi_21 and phi_31 are integrated independently over
the two-torus with a periodic trapezoidal rule.  This is a Haar average on
U(1)^2, not an average along a finite L/E trajectory.  Consequently the
result is independent of the neutrino mass ordering and mass splittings.

The script verifies two nearby local maxima:

* the complete 12-state qutrit stabilizer Renyi entropy; and
* the probability-only encoded nonlocal functional.

It writes a machine-readable numerical record and a PRD-width vector figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.optimize import minimize

from neutrino_magic_check import ORDERINGS, PAULIS, STABILIZERS, pmns
from neutrino_mode_nonlocal_scan import nonlocal_magic_from_probability


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "note_outputs"
DEFAULT_FIGURE_DIR = DEFAULT_OUTPUT_DIR / "final"
DEFAULT_JSON = DEFAULT_OUTPUT_DIR / "phase_averaged_resource_landscape.json"
FROZEN_CATALOGUE = DEFAULT_OUTPUT_DIR / "phase_averaged_landscape_catalogue.json"
FROZEN_CATALOGUE_SHA256 = (
    "3114AC1A51B8A9DF1ABEE2564BA5E4AB8B4517EA994B3139978047E7D3679BEF"
)

PARAMETER_NAMES = [
    "theta12_deg",
    "theta13_deg",
    "theta23_deg",
    "delta_cp_deg",
]
ANGLE_BOUNDS = [(0.0, 90.0)] * 3
FULL_BOUNDS = [*ANGLE_BOUNDS, (0.0, 360.0)]
QUTRIT_SEED = np.array([35.62, 12.55, 54.88, 215.96])
NONLOCAL_SEED = np.array([35.90, 11.98, 54.10, 180.0])
DERIVATIVE_STEPS_DEG = np.array([0.02, 0.02, 0.02, 0.05])


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def canonical_point(point: np.ndarray) -> np.ndarray:
    result = np.asarray(point, dtype=float).copy()
    result[3] %= 360.0
    return result


@dataclass
class PhaseTorusAverage:
    """Periodic N x N quadrature on independent propagation phases."""

    n: int

    def __post_init__(self) -> None:
        if self.n < 3:
            raise ValueError("The periodic quadrature needs at least three nodes per phase")
        axis = 2.0 * np.pi * np.arange(self.n, dtype=float) / self.n
        phi21, phi31 = np.meshgrid(axis, axis, indexing="ij")
        self.phase_factors = np.vstack(
            [
                np.ones(self.n * self.n, dtype=complex),
                np.exp(-1j * phi21.ravel()),
                np.exp(-1j * phi31.ravel()),
            ]
        )

    def qutrit_sre(self, point_deg: np.ndarray) -> float:
        """Average M_2 over phases and all 12 qutrit stabilizer inputs."""
        point = canonical_point(point_deg)
        mixing = pmns(np.deg2rad(point[:3]), point[3])
        mass_initial = mixing.conj().T @ STABILIZERS
        flavor_states = np.einsum(
            "ij,jk,jl->ikl",
            mixing,
            mass_initial,
            self.phase_factors,
            optimize=True,
        )
        expectations = np.einsum(
            "ikl,pij,jkl->pkl",
            flavor_states.conj(),
            PAULIS,
            flavor_states,
            optimize=True,
        )
        pauli_fourth_moment = np.sum(np.abs(expectations) ** 4, axis=0) / 3.0
        m2 = -np.log(np.clip(pauli_fourth_moment, 1.0e-15, None)) / np.log(3.0)
        return float(np.mean(m2))

    def nonlocal_value(self, point_deg: np.ndarray) -> float:
        """Average the encoded probability-only functional over all 3 x 3 channels."""
        point = canonical_point(point_deg)
        mixing = pmns(np.deg2rad(point[:3]), point[3])
        evolution = np.einsum(
            "ai,il,bi->abl",
            mixing,
            self.phase_factors,
            mixing.conj(),
            optimize=True,
        )
        probabilities = np.abs(evolution) ** 2
        return float(np.mean(nonlocal_magic_from_probability(probabilities)))

    def probability_residuals(self, point_deg: np.ndarray) -> dict[str, float]:
        point = canonical_point(point_deg)
        mixing = pmns(np.deg2rad(point[:3]), point[3])
        evolution = np.einsum(
            "ai,il,bi->abl",
            mixing,
            self.phase_factors,
            mixing.conj(),
            optimize=True,
        )
        probabilities = np.abs(evolution) ** 2
        return {
            "max_row_sum_residual": float(
                np.max(np.abs(np.sum(probabilities, axis=1) - 1.0))
            ),
            "max_column_sum_residual": float(
                np.max(np.abs(np.sum(probabilities, axis=0) - 1.0))
            ),
        }


def optimize_qutrit(calc: PhaseTorusAverage, start: np.ndarray) -> dict:
    result = minimize(
        lambda point: -calc.qutrit_sre(point),
        canonical_point(start),
        method="L-BFGS-B",
        bounds=FULL_BOUNDS,
        options={"maxiter": 1000, "ftol": 1.0e-15, "gtol": 1.0e-9, "maxls": 80},
    )
    point = canonical_point(result.x)
    return {
        "point_deg": point,
        "value": calc.qutrit_sre(point),
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
    }


def optimize_nonlocal(calc: PhaseTorusAverage, start: np.ndarray) -> dict:
    """Optimize the angles on the exact delta_CP = 180 degree symmetry section."""
    result = minimize(
        lambda angles: -calc.nonlocal_value(np.r_[angles, 180.0]),
        np.asarray(start[:3], dtype=float),
        method="L-BFGS-B",
        bounds=ANGLE_BOUNDS,
        options={"maxiter": 1000, "ftol": 1.0e-15, "gtol": 1.0e-10, "maxls": 80},
    )
    point = np.r_[result.x, 180.0]
    return {
        "point_deg": point,
        "value": calc.nonlocal_value(point),
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "phase_constraint": "delta_cp = 180 deg, an exact reflection-symmetry section",
    }


def finite_derivatives(
    function: Callable[[np.ndarray], float],
    point: np.ndarray,
    steps: np.ndarray = DERIVATIVE_STEPS_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    point = canonical_point(point)
    steps = np.asarray(steps, dtype=float)
    dimension = len(point)
    basis = np.eye(dimension)
    center = function(point)
    gradient = np.empty(dimension)
    hessian = np.empty((dimension, dimension))
    for i in range(dimension):
        hi = steps[i]
        plus = canonical_point(point + hi * basis[i])
        minus = canonical_point(point - hi * basis[i])
        f_plus = function(plus)
        f_minus = function(minus)
        gradient[i] = (f_plus - f_minus) / (2.0 * hi)
        hessian[i, i] = (f_plus - 2.0 * center + f_minus) / hi**2
        for j in range(i):
            hj = steps[j]
            f_pp = function(canonical_point(point + hi * basis[i] + hj * basis[j]))
            f_pm = function(canonical_point(point + hi * basis[i] - hj * basis[j]))
            f_mp = function(canonical_point(point - hi * basis[i] + hj * basis[j]))
            f_mm = function(canonical_point(point - hi * basis[i] - hj * basis[j]))
            mixed = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian[j, i] = mixed
    return gradient, hessian


def derivative_record(
    function: Callable[[np.ndarray], float], point: np.ndarray
) -> dict:
    gradient, hessian = finite_derivatives(function, point)
    eigenvalues = np.linalg.eigvalsh(hessian)
    return {
        "finite_difference_steps_deg": DERIVATIVE_STEPS_DEG.tolist(),
        "gradient_per_degree": gradient.tolist(),
        "gradient_norm_per_degree": float(np.linalg.norm(gradient)),
        "hessian_per_degree2": hessian.tolist(),
        "hessian_eigenvalues_per_degree2": eigenvalues.tolist(),
        "negative_definite_hessian": bool(np.max(eigenvalues) < 0.0),
    }


def qutrit_conjugate(point: np.ndarray) -> np.ndarray:
    partner = canonical_point(point)
    partner[3] = (-partner[3]) % 360.0
    return partner


def nonlocal_simple_orbit(point: np.ndarray) -> list[np.ndarray]:
    """Exact four-point suborbit from row/column exchange symmetries."""
    t12, t13, t23, delta = canonical_point(point)
    raw = [
        [t12, t13, t23, delta],
        [t12, t13, 90.0 - t23, delta + 180.0],
        [90.0 - t12, t13, t23, delta + 180.0],
        [90.0 - t12, t13, 90.0 - t23, delta],
    ]
    return [canonical_point(np.asarray(candidate, dtype=float)) for candidate in raw]


def periodic_distance(first_deg: float, second_deg: float) -> float:
    return float(abs((first_deg - second_deg + 180.0) % 360.0 - 180.0))


def nearest_phase_distance(reference_deg: float, peaks_deg: list[float]) -> dict:
    distances = [periodic_distance(reference_deg, peak) for peak in peaks_deg]
    index = int(np.argmin(distances))
    return {
        "reference_deg": float(reference_deg),
        "nearest_peak_deg": float(peaks_deg[index]),
        "distance_deg": float(distances[index]),
    }


def periodic_interval_segments(interval_deg: np.ndarray) -> list[tuple[float, float]]:
    lower, upper = map(float, interval_deg)
    if upper <= 360.0:
        return [(lower, upper)]
    return [(lower, 360.0), (0.0, upper - 360.0)]


def in_periodic_interval(value_deg: float, interval_deg: np.ndarray) -> bool:
    value = float(value_deg) % 360.0
    return any(lower <= value <= upper for lower, upper in periodic_interval_segments(interval_deg))


def periodic_distance_to_interval(value_deg: float, interval_deg: np.ndarray) -> float:
    value = float(value_deg) % 360.0
    segments = periodic_interval_segments(interval_deg)
    if any(lower <= value <= upper for lower, upper in segments):
        return 0.0
    endpoints = [endpoint for segment in segments for endpoint in segment]
    return float(min(periodic_distance(value, endpoint) for endpoint in endpoints))


def stabilizer_zero_benchmark() -> dict:
    """At zero propagation phase, every stabilizer input must have M_2 = 0."""
    states = STABILIZERS
    expectations = np.einsum(
        "ik,pij,jk->pk", states.conj(), PAULIS, states, optimize=True
    )
    moments = np.sum(np.abs(expectations) ** 4, axis=0) / 3.0
    m2 = -np.log(np.clip(moments, 1.0e-15, None)) / np.log(3.0)
    purity_sums = np.sum(np.abs(expectations) ** 2, axis=0)
    return {
        "max_abs_m2": float(np.max(np.abs(m2))),
        "max_pauli_purity_sum_residual_from_3": float(
            np.max(np.abs(purity_sums - 3.0))
        ),
    }


def local_direction_check(
    function: Callable[[np.ndarray], float], point: np.ndarray, seed: int
) -> dict:
    rng = np.random.default_rng(seed)
    center = function(point)
    checks = []
    for radius in (0.01, 0.05, 0.20):
        directions = rng.normal(size=(32, 4))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        values = [function(canonical_point(point + radius * direction)) for direction in directions]
        checks.append(
            {
                "radius_deg": radius,
                "directions": len(values),
                "largest_neighbor_minus_center": float(np.max(values) - center),
            }
        )
    return {"seed": seed, "checks": checks}


def serialize_optimization(record: dict) -> dict:
    output = dict(record)
    output["point_deg"] = np.asarray(output["point_deg"], dtype=float).tolist()
    return output


def draw_interval_strip(
    axis: plt.Axes,
    three_sigma: np.ndarray,
    one_sigma: np.ndarray,
    y: float,
    height: float,
    color: str,
    label: str,
) -> None:
    for lower, upper in periodic_interval_segments(three_sigma):
        axis.add_patch(
            Rectangle(
                (lower, y),
                upper - lower,
                height,
                facecolor=color,
                edgecolor="none",
                alpha=0.18,
                zorder=0,
            )
        )
    for lower, upper in periodic_interval_segments(one_sigma):
        axis.add_patch(
            Rectangle(
                (lower, y + 0.18 * height),
                upper - lower,
                0.64 * height,
                facecolor=color,
                edgecolor="none",
                alpha=0.52,
                zorder=1,
            )
        )
    lower = periodic_interval_segments(three_sigma)[0][0]
    axis.text(
        lower + 4.0,
        y + 0.5 * height,
        label + r" $1\sigma/3\sigma$",
        color=color,
        va="center",
        fontsize=6.0,
    )


def load_frozen_catalogue(path: Path = FROZEN_CATALOGUE) -> tuple[dict, str, int]:
    """Read the release catalogue without permitting accidental regeneration."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest().upper()
    if digest != FROZEN_CATALOGUE_SHA256:
        raise RuntimeError(
            "Frozen catalogue hash mismatch: "
            f"expected {FROZEN_CATALOGUE_SHA256}, got {digest}"
        )
    return json.loads(raw.decode("utf-8")), digest, path.stat().st_mtime_ns


def phase_alignment_from_catalogue(catalogue: dict) -> dict[str, dict[str, float]]:
    """Derive the held-out phase distances from the selected family orbit."""
    references = catalogue["angle_only_selection"]["references"]
    no_entry = references["NuFIT_6.1_NO"]["ranking"][0]
    io_entry = references["NuFIT_6.1_IO"]["ranking"][0]
    no_orbit = [float(value) for value in no_entry["phase_orbit_after_selection_deg"]]
    io_orbit = [float(value) for value in io_entry["phase_orbit_after_selection_deg"]]
    if len(no_orbit) != 2 or not np.allclose(no_orbit, io_orbit, atol=1.0e-9):
        raise ValueError("NO and IO must expose the same two-point selected phase orbit")
    output: dict[str, dict[str, float]] = {}
    for ordering, entry in (("NO", no_entry), ("IO", io_entry)):
        reference = float(ORDERINGS[ordering]["delta_deg"])
        nearest = nearest_phase_distance(reference, no_orbit)
        output[ordering] = {
            "reference_deg": reference,
            "nearest_peak_deg": nearest["nearest_peak_deg"],
            "distance_deg": nearest["distance_deg"],
        }
    return output


def make_catalogue_figure(catalogue: dict, output_dir: Path) -> tuple[Path, Path]:
    """Draw the two-step catalogue selection and held-out-phase comparison."""
    configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "phase_averaged_resource_landscape.pdf"
    png_path = output_dir / "phase_averaged_resource_landscape.png"

    references = catalogue["angle_only_selection"]["references"]
    rankings = {
        ordering: references[f"NuFIT_6.1_{ordering}"]["ranking"]
        for ordering in ("NO", "IO")
    }
    if any(len(entries) != 23 for entries in rankings.values()):
        raise ValueError("The production plot requires 23 strict qutrit families per ordering")
    selected_family = int(catalogue["angle_only_selection"]["common_selected_family_index"])
    if any(int(entries[0]["family_index"]) != selected_family for entries in rankings.values()):
        raise ValueError("The common selected family is not rank one in both references")

    no_orbit = [
        float(value)
        for value in rankings["NO"][0]["phase_orbit_after_selection_deg"]
    ]
    phase_comparison = phase_alignment_from_catalogue(catalogue)

    selected_color = "#D55E00"  # vermilion, colorblind-readable
    no_color = "#0072B2"  # blue
    io_color = "#CC79A7"  # reddish purple
    neutral_color = "#8A8A8A"
    dark = "#202020"

    fig, (phase, selection) = plt.subplots(
        1,
        2,
        figsize=(7.08, 3.30),
        gridspec_kw={"width_ratios": [1.18, 0.98]},
    )

    # Panel (b): every strict family is shown on one shared three-angle axis.
    # The small deterministic vertical spread keeps coincident values visible
    # without turning the strip into a density estimate.
    row_y = {"NO": 1.0, "IO": 0.0}
    jitter = np.linspace(-0.15, 0.15, 23)
    for ordering, color in (("NO", no_color), ("IO", io_color)):
        entries = rankings[ordering]
        y = row_y[ordering]
        for index, entry in enumerate(entries):
            family = int(entry["family_index"])
            x = float(entry["distance_3d_deg"])
            if family == selected_family:
                selection.scatter(
                    [x], [y + jitter[index]], marker="*", s=104,
                    color=selected_color, edgecolors="white", linewidths=0.55, zorder=5,
                )
            elif index == 1:
                selection.scatter(
                    [x], [y + jitter[index]], marker="D", s=33,
                    color=color, edgecolors="white", linewidths=0.45, zorder=4,
                )
            else:
                selection.scatter(
                    [x], [y + jitter[index]], marker="o", s=18,
                    color=neutral_color, edgecolors="white", linewidths=0.35,
                    alpha=0.9, zorder=3,
                )

        selected = entries[0]
        next_entry = entries[1]
        selected_x = float(selected["distance_3d_deg"])
        next_x = float(next_entry["distance_3d_deg"])
        selection.annotate(
            r"same family $\mathcal{F}_\star$",
            xy=(selected_x, y + jitter[0]),
            xytext=(selected_x + 3.4, y + 0.21),
            color=selected_color,
            fontsize=6.8,
            ha="left",
            va="bottom",
            arrowprops={"arrowstyle": "-", "color": selected_color, "lw": 0.65},
        )
        selection.text(
            selected_x,
            y - 0.24,
            f"{selected_x:.2f}\N{DEGREE SIGN}",
            color=selected_color,
            fontsize=6.6,
            ha="center",
            va="top",
        )
        selection.annotate(
            f"next {next_x:.2f}\N{DEGREE SIGN}",
            xy=(next_x, y + jitter[1]),
            xytext=(next_x + 2.5, y - 0.20),
            color=color,
            fontsize=6.5,
            ha="left",
            va="top",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55},
        )

    selection.set_xlim(0.0, 72.0)
    selection.set_ylim(-0.40, 1.40)
    selection.set_xticks([0, 20, 40, 60])
    selection.set_yticks([0.0, 1.0], ["IO", "NO"])
    selection.set_xlabel(
        r"three-angle distance $d_3$ (deg; $\delta_{\rm CP}$ excluded)"
    )
    selection.set_ylabel("NuFIT ordering")
    selection.set_title(
        r"CP-blind family selection", pad=4.0
    )
    selection.grid(axis="x", color="#B8B8B8", alpha=0.35, lw=0.5)
    selection.text(
        0.02, 0.965, "(b)", transform=selection.transAxes,
        va="top", fontweight="bold", color=dark,
    )
    selection.text(
        0.98, 0.965, "23 strict families per row",
        transform=selection.transAxes, ha="right", va="top", fontsize=6.6, color=dark,
    )
    selection.legend(
        handles=[
            mpl.lines.Line2D([], [], marker="o", linestyle="none", color=neutral_color,
                             markeredgecolor="white", markersize=4.0, label="other families"),
            mpl.lines.Line2D([], [], marker="*", linestyle="none", color=selected_color,
                             markeredgecolor="white", markersize=7.0, label=r"same $\mathcal{F}_\star$"),
            mpl.lines.Line2D([], [], marker="D", linestyle="none", color=io_color,
                             markeredgecolor="white", markersize=4.2, label="next-nearest"),
        ],
        loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.35,
        borderaxespad=0.2,
    )

    # Panel (a): the withheld phase is displayed on one complete periodic axis.
    # Pale bands are 3 sigma; darker bands are 1 sigma.  The IO star remains
    # inside 3 sigma, so its separation is not presented as an exclusion.
    y_positions = {"NO": 1.0, "IO": 0.0}
    band_height = 0.23
    for ordering, color in (("NO", no_color), ("IO", io_color)):
        y = y_positions[ordering]
        three_sigma = ORDERINGS[ordering]["three_sigma"][3]
        one_sigma = ORDERINGS[ordering]["one_sigma"][3]
        for lower, upper in periodic_interval_segments(three_sigma):
            phase.add_patch(Rectangle(
                (lower, y - band_height), upper - lower, 2 * band_height,
                facecolor=color, edgecolor="none", alpha=0.15, zorder=0,
            ))
        for lower, upper in periodic_interval_segments(one_sigma):
            phase.add_patch(Rectangle(
                (lower, y - 0.52 * band_height), upper - lower, 1.04 * band_height,
                facecolor=color, edgecolor="none", alpha=0.52, zorder=1,
            ))
        best_fit = phase_comparison[ordering]["reference_deg"]
        nearest_peak = phase_comparison[ordering]["nearest_peak_deg"]
        phase.scatter(
            [best_fit], [y], marker="o", s=37, color=color,
            edgecolors="white", linewidths=0.55, zorder=5,
        )
        phase.scatter(
            [nearest_peak], [y + 0.015], marker="*", s=92, color=selected_color,
            edgecolors="white", linewidths=0.55, zorder=6,
        )
        if ordering == "NO":
            phase.text(
                best_fit + 7.0, y - 0.31,
                rf"$d_\delta={phase_comparison[ordering]['distance_deg']:.3f}^\circ$",
                color=no_color, fontsize=6.7, ha="center", va="top", fontweight="bold",
            )
        else:
            phase.annotate(
                "", xy=(nearest_peak, y - 0.27), xytext=(best_fit, y - 0.27),
                arrowprops={"arrowstyle": "<->", "color": io_color, "lw": 0.85},
            )
            phase.text(
                0.5 * (nearest_peak + best_fit), y - 0.39,
                rf"$d_\delta={phase_comparison[ordering]['distance_deg']:.3f}^\circ$",
                color=io_color, fontsize=6.7, ha="center", va="top", fontweight="bold",
            )

    for peak in sorted(no_orbit):
        phase.axvline(peak, color=selected_color, lw=0.65, alpha=0.34, zorder=2)
        phase.scatter(
            [peak], [1.38], marker="*", s=72, color=selected_color,
            edgecolors="white", linewidths=0.5, zorder=6,
        )
    phase.text(
        356.0, 1.62,
        r"SRE orbit: $144.041^\circ$, $215.959^\circ$",
        color=selected_color, ha="right", va="bottom", fontsize=6.5,
    )
    phase.axvline(
        180.0, color=neutral_color, lw=0.8, linestyle=(0, (2.0, 2.0)),
        alpha=0.9, zorder=2,
    )
    phase.text(
        356.5, 1.27, r"dark: $1\sigma$  |  pale: $3\sigma$",
        color=dark, fontsize=6.5, ha="right", va="bottom",
    )
    phase.text(
        350.5, 0.79, r"NO: fixed $180^\circ$ inside $1\sigma$",
        color=no_color, ha="right", va="center", fontsize=6.5,
    )
    phase.text(
        350.5, 0.43, r"IO: fixed $180^\circ$ outside $3\sigma$",
        color=io_color, ha="right", va="center", fontsize=6.5,
    )
    phase.set_xlim(0.0, 360.0)
    phase.set_ylim(-0.68, 1.70)
    phase.set_xticks([0, 90, 180, 270, 360])
    phase.set_yticks([0.0, 1.0], ["IO", "NO"])
    phase.set_xlabel(r"$\delta_{\rm CP}$ (deg; full period)")
    phase.set_ylabel("ordering")
    phase.set_title("Two complementary CP tests", pad=4.0)
    phase.grid(axis="x", color="#B8B8B8", alpha=0.35, lw=0.5)
    phase.text(0.02, 0.965, "(a)", transform=phase.transAxes,
               va="top", fontweight="bold", color=dark)
    phase.legend(
        handles=[
            mpl.lines.Line2D([], [], marker="o", linestyle="none", color=no_color,
                             markeredgecolor="white", markersize=4.3, label="NuFIT best fit"),
            mpl.lines.Line2D([], [], marker="*", linestyle="none", color=selected_color,
                             markeredgecolor="white", markersize=6.8, label="selected SRE peak"),
            mpl.lines.Line2D([], [], linestyle=(0, (2.0, 2.0)), color=neutral_color,
                             lw=0.8, label=r"same fixed $180^\circ$ slice"),
        ],
        loc="lower left", frameon=False, fontsize=6.5, handletextpad=0.35,
        borderaxespad=0.2,
    )

    fig.subplots_adjust(left=0.075, right=0.955, bottom=0.17, top=0.90, wspace=0.30)
    # Keep the physical PRD column width exact; the global style uses tight
    # bounding boxes for older plots, which would silently enlarge this asset.
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(pdf_path, bbox_inches=None)
        fig.savefig(png_path, dpi=360, bbox_inches=None)
    plt.close(fig)
    return pdf_path, png_path


def make_figure(
    output_dir: Path,
    delta_axis: np.ndarray,
    delta_values: np.ndarray,
    qutrit_point: np.ndarray,
    nonlocal_point: np.ndarray,
    phase_comparison: dict,
) -> tuple[Path, Path]:
    configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "phase_averaged_resource_landscape.pdf"
    png_path = output_dir / "phase_averaged_resource_landscape.png"

    qutrit_color = "#B05A00"
    nonlocal_color = "#007C83"
    no_color = "#1F6E8C"
    io_color = "#A23B58"
    curve_color = "#252525"

    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.08, 3.05),
        gridspec_kw={"width_ratios": [1.42, 1.0]},
    )

    left.plot(delta_axis, delta_values, color=curve_color, lw=1.45, label="qutrit SRE")
    peak_phases = [qutrit_point[3] % 360.0, (-qutrit_point[3]) % 360.0]
    peak_value = float(np.max(delta_values))
    left.scatter(
        peak_phases,
        [peak_value, peak_value],
        marker="*",
        s=65,
        color=qutrit_color,
        edgecolors="white",
        linewidths=0.45,
        zorder=5,
        label="conjugate maxima",
    )

    for ordering, color, linestyle in (
        ("NO", no_color, "--"),
        ("IO", io_color, (0, (1.5, 1.5))),
    ):
        best_fit = float(ORDERINGS[ordering]["delta_deg"])
        best_value = float(np.interp(best_fit, delta_axis, delta_values))
        left.axvline(
            best_fit,
            color=color,
            lw=1.05,
            linestyle=linestyle,
            label=rf"{ordering} NuFIT $\delta_{{\rm CP}}$ best fit",
            zorder=2,
        )
        left.scatter(
            [best_fit],
            [best_value],
            s=21,
            color=color,
            edgecolors="white",
            linewidths=0.4,
            zorder=6,
        )

    data_min = float(np.min(delta_values))
    data_max = float(np.max(delta_values))
    data_span = data_max - data_min
    plot_bottom = data_min - 0.08 * data_span

    left.set_xlim(0.0, 360.0)
    left.set_ylim(plot_bottom, data_max + 0.08 * data_span)
    left.set_xticks([0, 90, 180, 270, 360])
    left.set_xlabel(r"$\delta_{\rm CP}$ (deg)")
    left.set_ylabel(r"phase-averaged qutrit SRE $\overline{M}_2$")
    left.set_title("Full CP profile of the angle-selected SRE branch", pad=4.0)
    left.grid(axis="x", color="#B8B8B8", alpha=0.32, lw=0.5)
    left.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02))
    left.text(0.015, 0.965, "(a)", transform=left.transAxes, va="top", fontweight="bold")

    # The second panel uses one common phase axis for both orderings.  The dark
    # band is 1 sigma and the pale band is 3 sigma; delta_CP is excluded from
    # the three-angle rule that selects the resource branch.
    y_positions = {"NO": 1.0, "IO": 0.0}
    row_height = 0.22
    for ordering, color in (("NO", no_color), ("IO", io_color)):
        y = y_positions[ordering]
        three_sigma = ORDERINGS[ordering]["three_sigma"][3]
        one_sigma = ORDERINGS[ordering]["one_sigma"][3]
        for lower, upper in periodic_interval_segments(three_sigma):
            right.add_patch(
                Rectangle(
                    (lower, y - row_height),
                    upper - lower,
                    2 * row_height,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.18,
                    zorder=0,
                )
            )
        for lower, upper in periodic_interval_segments(one_sigma):
            right.add_patch(
                Rectangle(
                    (lower, y - 0.56 * row_height),
                    upper - lower,
                    1.12 * row_height,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.55,
                    zorder=1,
                )
            )
        best_fit = float(ORDERINGS[ordering]["delta_deg"])
        right.scatter(
            [best_fit],
            [y],
            marker="o",
            s=30,
            color=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
        )
        right.scatter(
            [phase_comparison[ordering]["nearest_peak_deg"]],
            [y],
            marker="*",
            s=66,
            color=qutrit_color,
            edgecolors="white",
            linewidths=0.45,
            zorder=6,
        )

    for peak in peak_phases:
        right.scatter(
            [peak],
            [1.43],
            marker="*",
            s=72,
            color=qutrit_color,
            edgecolors="white",
            linewidths=0.45,
            zorder=6,
        )
        right.axvline(peak, color=qutrit_color, lw=0.7, alpha=0.32, zorder=2)
    right.text(
        0.5 * (peak_phases[0] + peak_phases[1]),
        1.58,
        "angle-selected SRE peak orbit",
        color=qutrit_color,
        ha="center",
        va="bottom",
        fontsize=6.2,
    )

    # Draw the shortest periodic arrows from each experimental best fit to the
    # nearest member of the conjugate peak orbit.
    for ordering, color in (("NO", no_color), ("IO", io_color)):
        info = phase_comparison[ordering]
        y = y_positions[ordering]
        peak = info["nearest_peak_deg"]
        ref = info["reference_deg"]
        if info["distance_deg"] >= 10.0:
            right.annotate(
                "",
                xy=(peak, y - 0.31),
                xytext=(ref, y - 0.31),
                arrowprops={"arrowstyle": "<->", "color": color, "lw": 0.9},
            )
        right.text(
            0.5 * (peak + ref),
            y - 0.47,
            rf"$d_\delta={info['distance_deg']:.2f}^\circ$",
            color=color,
            ha="center",
            va="top",
            fontsize=6.8,
            fontweight="bold",
        )
    right.text(
        350.0,
        1.26,
        "inside $1\\sigma$",
        color=no_color,
        ha="right",
        va="center",
        fontsize=6.0,
    )
    right.text(
        350.0,
        0.27,
        "outside $1\\sigma$",
        color=io_color,
        ha="right",
        va="center",
        fontsize=6.0,
    )
    right.set_xlim(0.0, 360.0)
    right.set_ylim(-0.72, 1.78)
    right.set_xticks([0, 90, 180, 270, 360])
    right.set_yticks([0.0, 1.0], ["IO", "NO"])
    right.set_xlabel(r"$\delta_{\rm CP}$ (deg)")
    right.set_title("CP comparison after angle-only branch selection", pad=4.0)
    right.grid(axis="x", color="#B8B8B8", alpha=0.32, lw=0.5)
    right.text(
        0.02,
        0.965,
        "(b)",
        transform=right.transAxes,
        va="top",
        fontweight="bold",
    )

    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.90, wspace=0.28)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=360)
    plt.close(fig)
    return pdf_path, png_path


def run(convergence_nodes: list[int], phase_scan_points: int) -> dict:
    convergence = []
    qutrit_start = QUTRIT_SEED.copy()
    nonlocal_start = NONLOCAL_SEED.copy()
    for nodes in convergence_nodes:
        calculator = PhaseTorusAverage(nodes)
        qutrit_result = optimize_qutrit(calculator, qutrit_start)
        nonlocal_result = optimize_nonlocal(calculator, nonlocal_start)
        qutrit_start = qutrit_result["point_deg"]
        nonlocal_start = nonlocal_result["point_deg"]
        convergence.append(
            {
                "nodes_per_phase": nodes,
                "total_torus_nodes": nodes**2,
                "qutrit": serialize_optimization(qutrit_result),
                "nonlocal": serialize_optimization(nonlocal_result),
            }
        )

    final_nodes = convergence_nodes[-1]
    calculator = PhaseTorusAverage(final_nodes)
    qutrit_point = np.asarray(convergence[-1]["qutrit"]["point_deg"], dtype=float)
    nonlocal_point = np.asarray(convergence[-1]["nonlocal"]["point_deg"], dtype=float)
    qutrit_value = calculator.qutrit_sre(qutrit_point)
    nonlocal_value = calculator.nonlocal_value(nonlocal_point)

    for entry in convergence:
        q_point = np.asarray(entry["qutrit"]["point_deg"], dtype=float)
        n_point = np.asarray(entry["nonlocal"]["point_deg"], dtype=float)
        entry["qutrit"]["coordinate_drift_from_finest_deg"] = float(
            np.linalg.norm(q_point - qutrit_point)
        )
        entry["qutrit"]["value_difference_from_finest"] = float(
            entry["qutrit"]["value"] - qutrit_value
        )
        entry["nonlocal"]["coordinate_drift_from_finest_deg"] = float(
            np.linalg.norm(n_point - nonlocal_point)
        )
        entry["nonlocal"]["value_difference_from_finest"] = float(
            entry["nonlocal"]["value"] - nonlocal_value
        )

    qutrit_partner = qutrit_conjugate(qutrit_point)
    qutrit_orbit = [qutrit_point, qutrit_partner]
    qutrit_orbit_values = [calculator.qutrit_sre(point) for point in qutrit_orbit]
    nonlocal_orbit = nonlocal_simple_orbit(nonlocal_point)
    nonlocal_orbit_values = [calculator.nonlocal_value(point) for point in nonlocal_orbit]

    peak_phases = [float(point[3] % 360.0) for point in qutrit_orbit]
    phase_comparison = {}
    for ordering in ("NO", "IO"):
        comparison = nearest_phase_distance(ORDERINGS[ordering]["delta_deg"], peak_phases)
        reference_value = calculator.qutrit_sre(
            np.r_[qutrit_point[:3], ORDERINGS[ordering]["delta_deg"]]
        )
        comparison.update(
            {
                "reference_phase_value_at_fixed_peak_angles": reference_value,
                "reference_phase_to_peak_ratio": reference_value / qutrit_value,
                "nufit_one_sigma_interval_deg": ORDERINGS[ordering]["one_sigma"][3].tolist(),
                "nufit_three_sigma_interval_deg": ORDERINGS[ordering]["three_sigma"][3].tolist(),
                "nearest_peak_inside_one_sigma": in_periodic_interval(
                    comparison["nearest_peak_deg"], ORDERINGS[ordering]["one_sigma"][3]
                ),
                "nearest_peak_inside_three_sigma": in_periodic_interval(
                    comparison["nearest_peak_deg"], ORDERINGS[ordering]["three_sigma"][3]
                ),
                "nearest_peak_distance_to_one_sigma_deg": periodic_distance_to_interval(
                    comparison["nearest_peak_deg"], ORDERINGS[ordering]["one_sigma"][3]
                ),
                "nearest_peak_distance_to_three_sigma_deg": periodic_distance_to_interval(
                    comparison["nearest_peak_deg"], ORDERINGS[ordering]["three_sigma"][3]
                ),
            }
        )
        phase_comparison[ordering] = comparison

    delta_axis = np.linspace(0.0, 360.0, phase_scan_points)
    delta_values = np.array(
        [calculator.qutrit_sre(np.r_[qutrit_point[:3], delta]) for delta in delta_axis]
    )
    pdf_path, png_path = make_figure(
        DEFAULT_FIGURE_DIR,
        delta_axis,
        delta_values,
        qutrit_point,
        nonlocal_point,
        phase_comparison,
    )

    probability_residuals = calculator.probability_residuals(nonlocal_point)
    identity_probabilities = np.eye(3)
    identity_nonlocal = float(np.mean(nonlocal_magic_from_probability(identity_probabilities)))
    qutrit_derivatives = derivative_record(calculator.qutrit_sre, qutrit_point)
    nonlocal_derivatives = derivative_record(calculator.nonlocal_value, nonlocal_point)

    result = {
        "schema_version": 1,
        "parameter_order": PARAMETER_NAMES,
        "method": {
            "average": "uniform Haar average over independent phi21 and phi31 in [0, 2pi)",
            "quadrature": "tensor-product periodic trapezoidal rule; endpoint excluded",
            "nodes_per_phase": final_nodes,
            "total_torus_nodes": final_nodes**2,
            "ordering_dependence": (
                "none: independent torus phases remove all mass-splitting and NO/IO inputs"
            ),
            "qutrit_average": "mean over torus nodes and all 12 stabilizer initial states",
            "nonlocal_average": "mean over torus nodes and all 9 ordered flavor transitions",
        },
        "convergence": {
            "levels": convergence,
            "qutrit_max_abs_value_change": float(
                max(abs(entry["qutrit"]["value_difference_from_finest"]) for entry in convergence)
            ),
            "nonlocal_max_abs_value_change": float(
                max(abs(entry["nonlocal"]["value_difference_from_finest"]) for entry in convergence)
            ),
        },
        "qutrit_sre": {
            "definition": "M2 = -log_3[(1/3) sum_P |<psi|P|psi>|^4]",
            "representative_local_maximum": {
                "point_deg": qutrit_point.tolist(),
                "value": qutrit_value,
                "derivatives": qutrit_derivatives,
                "random_direction_validation": local_direction_check(
                    calculator.qutrit_sre, qutrit_point, seed=20260826
                ),
            },
            "conjugate_phase_orbit": [
                {"point_deg": point.tolist(), "value": value}
                for point, value in zip(qutrit_orbit, qutrit_orbit_values)
            ],
            "conjugation_value_residual": float(np.ptp(qutrit_orbit_values)),
            "fixed_angle_phase_cross_section": {
                "points": phase_scan_points,
                "phase_range_deg": [0.0, 360.0],
                "peak_phases_deg": sorted(peak_phases),
                "minimum_value": float(np.min(delta_values)),
                "maximum_value": qutrit_value,
                "nufit_comparison": phase_comparison,
            },
        },
        "encoded_nonlocal": {
            "definition": "mean[-ln(1 + 4 p(p-1)(1-2p)^2)] over transition probabilities",
            "representative_local_maximum": {
                "point_deg": nonlocal_point.tolist(),
                "value": nonlocal_value,
                "derivatives": nonlocal_derivatives,
                "random_direction_validation": local_direction_check(
                    calculator.nonlocal_value, nonlocal_point, seed=20260827
                ),
            },
            "exact_symmetry_suborbit": [
                {"point_deg": point.tolist(), "value": value}
                for point, value in zip(nonlocal_orbit, nonlocal_orbit_values)
            ],
            "symmetry_generators": [
                "(theta23, delta) -> (90 deg - theta23, delta + 180 deg)",
                "(theta12, delta) -> (90 deg - theta12, delta + 180 deg)",
            ],
            "orbit_value_residual": float(np.ptp(nonlocal_orbit_values)),
        },
        "cross_functional_comparison": {
            "qutrit_minus_nonlocal_angles_deg": (
                qutrit_point[:3] - nonlocal_point[:3]
            ).tolist(),
            "d3_deg": float(np.linalg.norm(qutrit_point[:3] - nonlocal_point[:3])),
        },
        "benchmarks_and_invariants": {
            "zero_phase_stabilizer": stabilizer_zero_benchmark(),
            "identity_evolution_nonlocal_value": identity_nonlocal,
            "probability_normalization": probability_residuals,
            "pmns_unitarity_residual": float(
                np.max(
                    np.abs(
                        pmns(np.deg2rad(nonlocal_point[:3]), nonlocal_point[3]).conj().T
                        @ pmns(np.deg2rad(nonlocal_point[:3]), nonlocal_point[3])
                        - np.eye(3)
                    )
                )
            ),
        },
        "outputs": {
            "figure_pdf": str(pdf_path.relative_to(ROOT)),
            "figure_png": str(png_path.relative_to(ROOT)),
            "json": str(DEFAULT_JSON.relative_to(ROOT)),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot the hash-verified frozen catalogue without computing or writing JSON",
    )
    parser.add_argument(
        "--catalogue",
        type=Path,
        default=FROZEN_CATALOGUE,
        help="Frozen catalogue consumed by --plot-only",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help="Directory receiving the PDF and PNG in --plot-only mode",
    )
    parser.add_argument(
        "--convergence-nodes",
        nargs="+",
        type=int,
        default=[61, 81, 101],
        help="Periodic nodes per independent phase; the final value is the production grid",
    )
    parser.add_argument(
        "--phase-scan-points",
        type=int,
        default=361,
        help="Number of displayed points on the closed 0--360 degree phase cross-section",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    if args.plot_only:
        catalogue, digest, mtime_ns = load_frozen_catalogue(args.catalogue)
        pdf_path, png_path = make_catalogue_figure(catalogue, args.figure_dir)
        print(json.dumps({
            "mode": "plot-only",
            "catalogue": str(args.catalogue),
            "catalogue_sha256": digest,
            "catalogue_mtime_ns": mtime_ns,
            "figure_pdf": str(pdf_path),
            "figure_png": str(png_path),
        }, indent=2))
        return

    nodes = sorted(set(args.convergence_nodes))
    if len(nodes) < 3:
        raise ValueError("At least three quadrature levels are required")
    result = run(nodes, args.phase_scan_points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
