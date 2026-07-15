"""Generate the summary figures used by the mode non-local-magic note."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.optimize import minimize

from neutrino_magic_check import MagicAverage, ORDERINGS
from neutrino_mode_nonlocal_scan import ModeNonlocalMagic


OUTPUT_DIR = Path("note_outputs")
CATALOGUE_PATH = OUTPUT_DIR / "mode_nonlocal_extrema.json"


def original_qutrit_calculator(ordering: str) -> MagicAverage:
    """Match Untitled13: CONV=1.27, 1200 samples, and no amplitude factor 2."""
    return MagicAverage(
        ordering,
        lmax_km=200_000.0,
        steps=1200,
        amplitude_phase_factor=1.27 / 1.267,
    )


def refine_original_qutrit_maxima() -> dict[str, dict]:
    starts = {
        "NO": [np.array([35.54, 12.22, 54.42])],
        "IO": [
            np.array([16.43, 17.69, 20.90]),
            np.array([36.00, 14.18, 55.35]),
        ],
    }
    bounds = {
        "NO": [(0.0, 45.0), (0.0, 90.0), (0.0, 90.0)],
        "IO": [(0.0, 90.0)] * 3,
    }
    results = {}
    for ordering in ("NO", "IO"):
        calc = original_qutrit_calculator(ordering)
        candidates = [
            minimize(
                lambda point: -calc(point),
                start,
                method="Nelder-Mead",
                bounds=bounds[ordering],
                options={"maxiter": 2000, "xatol": 1e-9, "fatol": 1e-12},
            )
            for start in starts[ordering]
        ]
        best = min(candidates, key=lambda result: result.fun)
        experimental = ORDERINGS[ordering]["exp_deg"]
        results[ordering] = {
            "maximum_point_deg": best.x.tolist(),
            "maximum_value": float(-best.fun),
            "experimental_point_deg": experimental.tolist(),
            "experimental_value": calc(experimental),
            "delta_cp_deg": ORDERINGS[ordering]["delta_deg"],
            "settings": {
                "conv": 1.27,
                "lmax_km": 200_000.0,
                "steps": 1200,
                "energy_gev": 1.0,
            },
            "other_refined_maxima": [
                {"point_deg": result.x.tolist(), "value": float(-result.fun)}
                for result in candidates
            ],
        }
    return results


def plot_original_qutrit_heatmaps(results: dict[str, dict], resolution: int = 40) -> Path:
    axis = np.linspace(0.0, 90.0, resolution)
    pairs = [
        (0, 1, r"$\theta_{12}$", r"$\theta_{13}$"),
        (0, 2, r"$\theta_{12}$", r"$\theta_{23}$"),
        (1, 2, r"$\theta_{13}$", r"$\theta_{23}$"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.5), constrained_layout=True)
    for row, ordering in enumerate(("NO", "IO")):
        calc = original_qutrit_calculator(ordering)
        maximum = np.asarray(results[ordering]["maximum_point_deg"], dtype=float)
        experimental = ORDERINGS[ordering]["exp_deg"]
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
                maximum[x_index], maximum[y_index], color="#27d3ff", marker="*",
                s=175, edgecolors="white", linewidths=1.0, label="refined maximum", zorder=5,
            )
            ax.scatter(
                experimental[x_index], experimental[y_index], color="#e31a1c", marker="X",
                s=75, edgecolors="white", linewidths=0.7, label="input best fit", zorder=5,
            )
            fixed = [index for index in range(3) if index not in (x_index, y_index)][0]
            fixed_label = [r"\theta_{12}", r"\theta_{13}", r"\theta_{23}"][fixed]
            ax.set_title(
                f"{ordering}: ${fixed_label}={maximum[fixed]:.2f}^\\circ$, "
                f"$\\delta={ORDERINGS[ordering]['delta_deg']:.0f}^\\circ$",
                fontsize=10,
            )
            ax.set_xlabel(x_label + " (deg)")
            ax.set_ylabel(y_label + " (deg)")
    axes[0, 0].legend(loc="upper right", framealpha=0.9, fontsize=8)
    fig.suptitle("Qutrit-SRE landscapes for NO and IO (original numerical setup)", fontsize=14)
    path = OUTPUT_DIR / "original_qutrit_sre_heatmaps.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_profiles(catalogue: list[dict]) -> Path:
    axes_values = [
        np.linspace(0.0, 90.0, 241),
        np.linspace(0.0, 90.0, 241),
        np.linspace(0.0, 90.0, 241),
        np.linspace(0.0, 360.0, 361),
    ]
    labels = [r"$\theta_{12}$", r"$\theta_{13}$", r"$\theta_{23}$", r"$\delta_{\rm CP}$"]
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.6))
    for row, entry in enumerate(catalogue):
        ordering = entry["ordering"]
        calc = ModeNonlocalMagic(ordering, steps=2401)
        experimental = np.asarray(entry["experimental_point"], dtype=float)
        nearby_maximum = np.asarray(
            entry["nearest_extremum_family"]["maximum"]["by_mixing_angles"]["representative_point"],
            dtype=float,
        )
        experimental_value = calc(experimental)
        for col, (axis_values, label) in enumerate(zip(axes_values, labels)):
            experimental_slice = []
            maximum_slice = []
            for coordinate in axis_values:
                point = experimental.copy()
                point[col] = coordinate
                experimental_slice.append(calc(point))
                point = nearby_maximum.copy()
                point[col] = coordinate
                maximum_slice.append(calc(point))
            experimental_slice = np.asarray(experimental_slice)
            maximum_slice = np.asarray(maximum_slice)
            ax = axes[row, col]
            ax.plot(
                axis_values, experimental_slice, color="#005a8d", lw=1.7,
                label="through input point",
            )
            ax.plot(
                axis_values, maximum_slice, color="#00875a", lw=1.4, ls="--",
                label="through nearest local maximum",
            )
            ax.axvline(experimental[col], color="#b51f2e", ls="--", lw=1.1)
            ax.scatter([experimental[col]], [experimental_value], color="#b51f2e", s=24, zorder=4)
            ax.scatter(
                [nearby_maximum[col]], [calc(nearby_maximum)],
                color="#00a6d6", marker="P", edgecolors="black", linewidths=0.4,
                s=42, zorder=4,
            )
            ax.set_xlabel(label + " (deg)")
            if col == 0:
                ax.set_ylabel(f"{ordering}\nmode non-local magic")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=7)
    fig.suptitle("Input-point and nearest-local-maximum one-dimensional profiles", y=1.01)
    fig.tight_layout()
    path = OUTPUT_DIR / "mode_nonlocal_parameter_profiles.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_angle_heatmaps(
    catalogue: list[dict], resolution: int = 81, through_maximum: bool = True
) -> Path:
    axis = np.linspace(0.0, 90.0, resolution)
    pairs = [
        (0, 1, r"$\theta_{12}$", r"$\theta_{13}$"),
        (0, 2, r"$\theta_{12}$", r"$\theta_{23}$"),
        (1, 2, r"$\theta_{13}$", r"$\theta_{23}$"),
    ]
    maps: list[list[np.ndarray]] = []
    for entry in catalogue:
        calc = ModeNonlocalMagic(entry["ordering"], steps=1201)
        experimental = np.asarray(entry["experimental_point"], dtype=float)
        anchor = (
            np.asarray(
                entry["nearest_extremum_family"]["maximum"]["by_mixing_angles"]["representative_point"],
                dtype=float,
            )
            if through_maximum
            else experimental
        )
        ordering_maps = []
        for x_index, y_index, _, _ in pairs:
            values = np.empty((resolution, resolution))
            for iy, y_value in enumerate(axis):
                for ix, x_value in enumerate(axis):
                    point = anchor.copy()
                    point[x_index] = x_value
                    point[y_index] = y_value
                    values[iy, ix] = calc(point)
            ordering_maps.append(values)
        maps.append(ordering_maps)

    all_values = np.concatenate([values.ravel() for row in maps for values in row])
    levels = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 41)
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2), constrained_layout=True)
    contour = None
    for row, entry in enumerate(catalogue):
        experimental = np.asarray(entry["experimental_point"], dtype=float)
        anchor = (
            np.asarray(
                entry["nearest_extremum_family"]["maximum"]["by_mixing_angles"]["representative_point"],
                dtype=float,
            )
            if through_maximum
            else experimental
        )
        for col, (x_index, y_index, x_label, y_label) in enumerate(pairs):
            ax = axes[row, col]
            values = maps[row][col]
            contour = ax.contourf(axis, axis, values, levels=levels, cmap="magma", extend="both")
            ax.contour(axis, axis, values, levels=10, colors="white", linewidths=0.35, alpha=0.35)
            ax.scatter(
                anchor[x_index], anchor[y_index],
                marker="P" if through_maximum else "X", s=150,
                color="#27d3ff" if through_maximum else "#e31a1c",
                edgecolors="black", linewidths=0.7,
                label="4D local maximum" if through_maximum else "input best fit",
                zorder=5,
            )
            if through_maximum:
                ax.scatter(
                    experimental[x_index], experimental[y_index], marker="X", s=75,
                    color="#e31a1c", edgecolors="white", linewidths=0.7,
                    label="input best-fit projection", zorder=6,
                )
            maximum_index = np.unravel_index(np.argmax(values), values.shape)
            minimum_index = np.unravel_index(np.argmin(values), values.shape)
            ax.scatter(
                axis[maximum_index[1]], axis[maximum_index[0]], marker="^", s=48,
                color="#55d66b", edgecolors="black", linewidths=0.5,
                label="global maximum on plotted slice", zorder=5,
            )
            ax.scatter(
                axis[minimum_index[1]], axis[minimum_index[0]], marker="v", s=48,
                color="#ffb000", edgecolors="black", linewidths=0.5,
                label="slice minimum", zorder=5,
            )
            ax.set_xlabel(x_label + " (deg)")
            ax.set_ylabel(y_label + " (deg)")
            fixed = [i for i in range(3) if i not in (x_index, y_index)][0]
            fixed_label = [r"\theta_{12}", r"\theta_{13}", r"\theta_{23}"][fixed]
            ax.set_title(
                f"{entry['ordering']}: ${fixed_label}={anchor[fixed]:.2f}^\\circ$, "
                f"$\\delta={anchor[3]:.0f}^\\circ$",
                fontsize=10,
            )
    axes[0, 0].legend(loc="upper right", framealpha=0.9, fontsize=7)
    if contour is not None:
        colorbar = fig.colorbar(contour, ax=axes, shrink=0.93, pad=0.015)
        colorbar.set_label("average flavor-mode non-local magic")
    fig.suptitle(
        "Two-dimensional angle slices through the verified 4D local maxima"
        if through_maximum
        else "Two-dimensional angle slices through the NO/IO input points",
        fontsize=15,
    )
    path = OUTPUT_DIR / (
        "mode_nonlocal_angle_heatmaps.png"
        if through_maximum
        else "mode_nonlocal_angle_heatmaps_input_slices.png"
    )
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_local_maximum_zooms(
    catalogue: list[dict], half_width_deg: float = 5.0, resolution: int = 101
) -> tuple[Path, list[dict]]:
    pairs = [
        (0, 1, r"$\theta_{12}$", r"$\theta_{13}$"),
        (0, 2, r"$\theta_{12}$", r"$\theta_{23}$"),
        (1, 2, r"$\theta_{13}$", r"$\theta_{23}$"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4), constrained_layout=True)
    checks = []
    for row, entry in enumerate(catalogue):
        ordering = entry["ordering"]
        calc = ModeNonlocalMagic(ordering, steps=4801)
        experimental = np.asarray(entry["experimental_point"], dtype=float)
        anchor = np.asarray(
            entry["nearest_extremum_family"]["maximum"]["by_mixing_angles"]["representative_point"],
            dtype=float,
        )
        anchor_value = calc(anchor)
        for col, (x_index, y_index, x_label, y_label) in enumerate(pairs):
            x_lo = max(0.0, min(anchor[x_index] - half_width_deg, experimental[x_index] - 1.0))
            x_hi = min(90.0, max(anchor[x_index] + half_width_deg, experimental[x_index] + 1.0))
            y_lo = max(0.0, min(anchor[y_index] - half_width_deg, experimental[y_index] - 1.0))
            y_hi = min(90.0, max(anchor[y_index] + half_width_deg, experimental[y_index] + 1.0))
            x_axis = np.unique(np.r_[np.linspace(x_lo, x_hi, resolution), anchor[x_index], experimental[x_index]])
            y_axis = np.unique(np.r_[np.linspace(y_lo, y_hi, resolution), anchor[y_index], experimental[y_index]])
            values = np.empty((len(y_axis), len(x_axis)))
            for iy, y_value in enumerate(y_axis):
                for ix, x_value in enumerate(x_axis):
                    point = anchor.copy()
                    point[x_index] = x_value
                    point[y_index] = y_value
                    values[iy, ix] = calc(point)
            maximum_index = np.unravel_index(np.argmax(values), values.shape)
            grid_maximum = np.array(
                [x_axis[maximum_index[1]], y_axis[maximum_index[0]]], dtype=float
            )
            center = np.array([anchor[x_index], anchor[y_index]], dtype=float)
            checks.append({
                "ordering": ordering,
                "coordinates": [x_index, y_index],
                "anchor_coordinates_deg": center.tolist(),
                "grid_maximum_coordinates_deg": grid_maximum.tolist(),
                "coordinate_offset_deg": (grid_maximum - center).tolist(),
                "anchor_value": anchor_value,
                "grid_maximum_value": float(values[maximum_index]),
                "minimum_drop_within_window": float(anchor_value - np.min(values)),
            })
            ax = axes[row, col]
            contour = ax.contourf(x_axis, y_axis, values, levels=40, cmap="magma")
            ax.contour(x_axis, y_axis, values, levels=12, colors="white", linewidths=0.45, alpha=0.55)
            fig.colorbar(contour, ax=ax, pad=0.015, format="%.6f")
            ax.scatter(
                anchor[x_index], anchor[y_index], marker="P", s=115,
                color="#27d3ff", edgecolors="black", linewidths=0.7,
                label="verified 4D local maximum", zorder=5,
            )
            ax.scatter(
                experimental[x_index], experimental[y_index], marker="X", s=70,
                color="#e31a1c", edgecolors="white", linewidths=0.7,
                label="input best-fit projection", zorder=6,
            )
            fixed = [index for index in range(3) if index not in (x_index, y_index)][0]
            fixed_label = [r"\theta_{12}", r"\theta_{13}", r"\theta_{23}"][fixed]
            ax.set_title(
                f"{ordering}: ${fixed_label}={anchor[fixed]:.3f}^\\circ$, "
                f"$\\delta={anchor[3]:.3f}^\\circ$",
                fontsize=9.5,
            )
            ax.set_xlabel(x_label + " (deg)")
            ax.set_ylabel(y_label + " (deg)")
    axes[0, 0].legend(loc="best", framealpha=0.9, fontsize=8)
    fig.suptitle("Local heat-map zooms centered on the verified 4D maxima", fontsize=14)
    path = OUTPUT_DIR / "mode_nonlocal_local_maximum_zooms.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path, checks


def plot_catalogue(catalogue: list[dict]) -> Path:
    norm = Normalize(vmin=0.0, vmax=0.205)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.3))
    for row, entry in enumerate(catalogue):
        ordering = entry["ordering"]
        experimental = np.asarray(entry["experimental_point"], dtype=float)
        nearest_min = entry["nearest_extremum_family"]["minimum"]["by_mixing_angles"]
        nearest_max = entry["nearest_extremum_family"]["maximum"]["by_mixing_angles"]
        for family_type, marker in (("minimum", "o"), ("maximum", "^")):
            families = entry["families"][family_type]
            points = np.asarray([x["representative_point"] for x in families], dtype=float)
            values = np.asarray([x["value_refined"] for x in families], dtype=float)
            label = "local minima" if family_type == "minimum" else "local maxima"
            axes[row, 0].scatter(
                points[:, 0], points[:, 1], c=values, norm=norm, cmap=cmap,
                marker=marker, s=55, edgecolors="black", linewidths=0.4, label=label,
            )
            axes[row, 1].scatter(
                points[:, 2], points[:, 3] % 360.0, c=values, norm=norm, cmap=cmap,
                marker=marker, s=55, edgecolors="black", linewidths=0.4,
            )

        axes[row, 0].scatter(
            experimental[0], experimental[1], marker="*", s=190,
            color="#d62728", edgecolors="white", linewidths=0.8, label="input best fit",
            zorder=5,
        )
        axes[row, 1].scatter(
            experimental[2], experimental[3], marker="*", s=190,
            color="#d62728", edgecolors="white", linewidths=0.8, zorder=5,
        )
        for nearest, color, marker in (
            (nearest_min, "#ffb000", "X"),
            (nearest_max, "#00a6d6", "P"),
        ):
            point = np.asarray(nearest["representative_point"], dtype=float)
            axes[row, 0].scatter(
                point[0], point[1], marker=marker, s=105, color=color,
                edgecolors="black", linewidths=0.6, zorder=6,
            )
            axes[row, 1].scatter(
                point[2], point[3] % 360.0, marker=marker, s=105, color=color,
                edgecolors="black", linewidths=0.6, zorder=6,
            )

        axes[row, 0].set_ylabel(f"{ordering}: " + r"$\theta_{13}$ (deg)")
        axes[row, 1].set_ylabel(f"{ordering}: " + r"$\delta_{\rm CP}$ (deg)")
        for ax in axes[row]:
            ax.grid(alpha=0.2)
    axes[1, 0].set_xlabel(r"$\theta_{12}$ (deg)")
    axes[1, 1].set_xlabel(r"$\theta_{23}$ (deg)")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, fraction=0.025, pad=0.025
    )
    colorbar.set_label("mode non-local magic")
    fig.suptitle("Validated numerical extremum families and input best-fit points", y=0.98)
    path = OUTPUT_DIR / "mode_nonlocal_extrema_catalogue.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    catalogue = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    qutrit_results = refine_original_qutrit_maxima()
    qutrit_results_path = OUTPUT_DIR / "original_qutrit_sre_results.json"
    qutrit_results_path.write_text(json.dumps(qutrit_results, indent=2), encoding="utf-8")
    zoom_path, zoom_checks = plot_local_maximum_zooms(catalogue)
    zoom_checks_path = OUTPUT_DIR / "mode_nonlocal_local_slice_checks.json"
    zoom_checks_path.write_text(json.dumps(zoom_checks, indent=2), encoding="utf-8")
    for path in (
        plot_original_qutrit_heatmaps(qutrit_results),
        plot_profiles(catalogue),
        plot_angle_heatmaps(catalogue, through_maximum=True),
        plot_angle_heatmaps(catalogue, through_maximum=False),
        zoom_path,
        plot_catalogue(catalogue),
        qutrit_results_path,
        zoom_checks_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
