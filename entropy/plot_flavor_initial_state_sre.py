"""Compare qutrit-SRE landscapes for flavor-eigenstate input ensembles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.optimize import differential_evolution, minimize

from neutrino_magic_check import MagicAverage, ORDERINGS


OUTPUT_DIR = Path("note_outputs")
BOUNDS = [(0.0, 90.0)] * 3 + [(0.0, 360.0)]
ENSEMBLES = {
    "three_flavor_average": {
        "indices": [0, 1, 2],
        "title": r"Three flavor eigenstates: $(\nu_e,\nu_\mu,\nu_\tau)$ average",
    },
    "nu_e": {"indices": [0], "title": r"Single initial state: $\nu_e$"},
    "nu_mu": {"indices": [1], "title": r"Single initial state: $\nu_\mu$"},
    "nu_tau": {"indices": [2], "title": r"Single initial state: $\nu_\tau$"},
}

# NuFIT 6.1 (2025), including SK atmospheric and IceCube 2024 tabulated chi2.
# These are marginal one-dimensional 3-sigma ranges; their Cartesian products
# are drawn only as visual reference boxes, not as correlated 2D contours.
NUFIT_61 = {
    "source": "http://www.nu-fit.org/?q=node/309",
    "table": "http://www.nu-fit.org/sites/default/files/v61.tbl-parameters.pdf",
    "dataset": "IC24 with SK atmospheric data",
    "NO": {
        "best_fit_deg": np.array([33.76, 8.62, 43.29, 212.0]),
        "three_sigma_deg": np.array([
            [32.54, 35.03], [8.26, 8.95], [41.27, 49.86], [125.0, 365.0]
        ]),
    },
    "IO": {
        "best_fit_deg": np.array([33.76, 8.65, 47.90, 274.0]),
        "three_sigma_deg": np.array([
            [32.54, 35.03], [8.32, 8.99], [41.51, 49.83], [203.0, 335.0]
        ]),
    },
}


class SelectedInitialStateSRE:
    """Average the ordinary qutrit SRE over selected stabilizer inputs and L."""

    def __init__(self, ordering: str, indices: list[int], steps: int) -> None:
        self.base = MagicAverage(
            ordering,
            lmax_km=200_000.0,
            steps=steps,
            energy_gev=1.0,
            amplitude_phase_factor=2.0,
        )
        self.indices = np.asarray(indices, dtype=int)

    def __call__(self, parameters_deg: np.ndarray) -> float:
        parameters = np.asarray(parameters_deg, dtype=float)
        self.base.delta_deg = float(parameters[3]) % 360.0
        values = self.base.values(parameters[:3])
        return float(np.mean(values[self.indices, :]))


def find_maximum(
    ordering: str,
    indices: list[int],
    discovery_steps: int,
    refine_steps: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    discovery = SelectedInitialStateSRE(ordering, indices, discovery_steps)
    broad = differential_evolution(
        lambda point: -discovery(point),
        BOUNDS,
        seed=seed,
        popsize=15,
        maxiter=100,
        polish=True,
        workers=1,
    )

    refined = SelectedInitialStateSRE(ordering, indices, refine_steps)
    experimental = NUFIT_61[ordering]["best_fit_deg"]
    starts = [broad.x, experimental]
    rng = np.random.default_rng(seed + 1000)
    starts.extend(rng.uniform([0.0, 0.0, 0.0, 0.0], [90.0, 90.0, 90.0, 360.0], size=(16, 4)))
    candidates = [
        minimize(
            lambda point: -refined(point),
            start,
            method="Nelder-Mead",
            bounds=BOUNDS,
            options={"maxiter": 2500, "xatol": 2e-7, "fatol": 2e-11},
        )
        for start in starts
    ]
    best = min(candidates, key=lambda result: result.fun)
    return np.asarray(best.x, dtype=float), float(-best.fun)


def plot_ensemble(
    name: str,
    specification: dict,
    results: dict,
    plot_steps: int,
    resolution: int,
    output_dir: Path,
) -> Path:
    pairs = [
        (0, 1, r"$\theta_{12}$", r"$\theta_{13}$"),
        (0, 2, r"$\theta_{12}$", r"$\theta_{23}$"),
        (1, 2, r"$\theta_{13}$", r"$\theta_{23}$"),
    ]
    labels = [r"\theta_{12}", r"\theta_{13}", r"\theta_{23}"]
    axis = np.linspace(0.0, 90.0, resolution)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4), constrained_layout=True)

    for row, ordering in enumerate(("NO", "IO")):
        calc = SelectedInitialStateSRE(ordering, specification["indices"], plot_steps)
        maximum = np.asarray(results[name][ordering]["maximum_point_deg"], dtype=float)
        experimental = NUFIT_61[ordering]["best_fit_deg"]
        three_sigma = NUFIT_61[ordering]["three_sigma_deg"]
        for col, (x_index, y_index, x_label, y_label) in enumerate(pairs):
            values = np.empty((resolution, resolution))
            for iy, y_value in enumerate(axis):
                for ix, x_value in enumerate(axis):
                    point = maximum.copy()
                    point[x_index] = x_value
                    point[y_index] = y_value
                    values[iy, ix] = calc(point)

            ax = axes[row, col]
            contour = ax.contourf(axis, axis, values, levels=40, cmap="magma")
            fig.colorbar(contour, ax=ax, pad=0.015, label=r"$\langle M_2\rangle_L$")
            ax.scatter(
                maximum[x_index], maximum[y_index], marker="*", s=175,
                color="#20cfe3", edgecolors="white", linewidths=0.9,
                label="numerical maximum", zorder=5,
            )
            ax.scatter(
                experimental[x_index], experimental[y_index], marker="X", s=75,
                color="#d62728", edgecolors="white", linewidths=0.7,
                label="NuFIT 6.1 best fit", zorder=6,
            )
            x_range = three_sigma[x_index]
            y_range = three_sigma[y_index]
            ax.add_patch(Rectangle(
                (x_range[0], y_range[0]),
                x_range[1] - x_range[0],
                y_range[1] - y_range[0],
                facecolor="#d62728",
                edgecolor="#ffffff",
                linewidth=2.2,
                alpha=0.32,
                label=r"NuFIT 6.1 marginal $3\sigma$ box",
                zorder=5,
            ))
            fixed = ({0, 1, 2} - {x_index, y_index}).pop()
            ax.set_title(
                f"{ordering}: ${labels[fixed]}={maximum[fixed]:.2f}^\\circ$, "
                f"$\\delta_{{CP}}={maximum[3]:.2f}^\\circ$",
                fontsize=10,
            )
            ax.set_xlabel(x_label + " (deg)")
            ax.set_ylabel(y_label + " (deg)")

    axes[0, 0].legend(loc="best", framealpha=0.9, fontsize=8)
    fig.suptitle(
        specification["title"] + ": ordinary qutrit SRE (four-parameter optimization)",
        fontsize=14,
    )
    output_path = output_dir / f"sre_initial_{name}_heatmaps.png"
    fig.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--discovery-steps", type=int, default=1201)
    parser.add_argument("--refine-steps", type=int, default=4801)
    parser.add_argument("--plot-steps", type=int, default=1201)
    parser.add_argument("--resolution", type=int, default=61)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for ensemble_index, (name, specification) in enumerate(ENSEMBLES.items()):
        results[name] = {}
        for ordering_index, ordering in enumerate(("NO", "IO")):
            point, value = find_maximum(
                ordering,
                specification["indices"],
                args.discovery_steps,
                args.refine_steps,
                seed=5100 + 100 * ensemble_index + ordering_index,
            )
            refined = SelectedInitialStateSRE(
                ordering, specification["indices"], args.refine_steps
            )
            experimental = NUFIT_61[ordering]["best_fit_deg"]
            three_sigma = NUFIT_61[ordering]["three_sigma_deg"]
            delta_distance = abs((point[3] - experimental[3] + 180.0) % 360.0 - 180.0)
            results[name][ordering] = {
                "initial_state_indices": specification["indices"],
                "settings": {
                    "lmax_km": 200_000.0,
                    "energy_gev": 1.0,
                    "amplitude_phase_factor": 2.0,
                    "discovery_steps": args.discovery_steps,
                    "refine_steps": args.refine_steps,
                    "plot_steps": args.plot_steps,
                    "plot_resolution": args.resolution,
                    "bounds_deg": BOUNDS,
                },
                "maximum_point_deg": point.tolist(),
                "maximum_value": value,
                "experimental_point_deg": experimental.tolist(),
                "experimental_three_sigma_deg": three_sigma.tolist(),
                "experimental_reference": {
                    "source": NUFIT_61["source"],
                    "table": NUFIT_61["table"],
                    "dataset": NUFIT_61["dataset"],
                    "box_interpretation": "Cartesian product of marginal 1D 3-sigma ranges",
                },
                "experimental_value": refined(experimental),
                "experimental_to_maximum_ratio": refined(experimental) / value,
                "angle_distance_deg": float(np.linalg.norm(point[:3] - experimental[:3])),
                "periodic_delta_distance_deg": float(delta_distance),
                "four_parameter_distance_deg": float(
                    np.hypot(np.linalg.norm(point[:3] - experimental[:3]), delta_distance)
                ),
            }

    result_path = args.output_dir / "sre_flavor_initial_state_results.json"
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, specification in ENSEMBLES.items():
        print(plot_ensemble(
            name, specification, results, args.plot_steps, args.resolution, args.output_dir
        ))
    print(result_path)


if __name__ == "__main__":
    main()
