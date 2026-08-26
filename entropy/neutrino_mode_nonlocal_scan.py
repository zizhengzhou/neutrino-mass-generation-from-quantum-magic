"""Four-parameter scan of an encoded, rephasing-invariant mode diagnostic.

The single-neutrino qutrit is embedded in the one-excitation sector of three
flavor modes.  Each single-mode cut is 2 x 4, so we explicitly restrict the
complement to the two-dimensional Schmidt support and use an encoded qubit.
The resulting diagnostic is the Qian-Wang two-qubit pure-state expression
evaluated on that encoded 2 x 2 state; it is not the unrestricted 2 x 4 NN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize

from neutrino_magic_check import DM21, HALF_PHASE_COEFFICIENT, ORDERINGS, pmns


def nonlocal_magic_from_probability(probability: np.ndarray) -> np.ndarray:
    """Encoded two-level mode diagnostic for Schmidt weights (p, 1-p)."""
    p = np.clip(probability, 0.0, 1.0)
    denominator = 1.0 + 4.0 * p * (p - 1.0) * (1.0 - 2.0 * p) ** 2
    return -np.log(np.clip(denominator, 1e-15, None))


class ModeNonlocalMagic:
    def __init__(
        self,
        ordering: str = "NO",
        lmax_km: float = 200_000.0,
        steps: int = 2401,
        energy_gev: float = 1.0,
        dm31_override: float | None = None,
    ) -> None:
        data = ORDERINGS[ordering]
        grid = np.linspace(0.0, lmax_km, steps)
        coefficient = 2.0 * HALF_PHASE_COEFFICIENT / energy_gev
        dm31 = data["dm31"] if dm31_override is None else float(dm31_override)
        splittings = np.array([0.0, DM21, dm31])
        self.phases = np.exp(-1j * coefficient * splittings[:, None] * grid[None, :])
        self.settings = {
            "lmax_km": lmax_km,
            "steps": steps,
            "energy_gev": energy_gev,
            "half_phase_coefficient": HALF_PHASE_COEFFICIENT,
            "phase_coefficient": coefficient,
            "dm31_eV2": dm31,
        }

    def __call__(self, parameters_deg: np.ndarray) -> float:
        theta = np.asarray(parameters_deg[:3], dtype=float)
        delta_deg = float(parameters_deg[3]) % 360.0
        u = pmns(np.deg2rad(theta), delta_deg)
        return self.from_mixing_matrix(u)

    def from_mixing_matrix(self, u: np.ndarray) -> float:
        """Evaluate the diagnostic directly on a unitary mixing matrix."""
        u = np.asarray(u, dtype=complex)
        if u.shape != (3, 3):
            raise ValueError("mixing matrix must have shape (3, 3)")
        evolution = np.einsum(
            "ai,il,bi->abl", u, self.phases, u.conj(), optimize=True
        )
        probabilities = np.abs(evolution) ** 2
        return float(np.mean(nonlocal_magic_from_probability(probabilities)))


def periodic_point(point: np.ndarray) -> np.ndarray:
    result = np.asarray(point, dtype=float).copy()
    result[3] %= 360.0
    return result


def finite_derivatives(fun, point: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    point = np.asarray(point, dtype=float)
    n = len(point)
    basis = np.eye(n)
    f0 = fun(point)
    gradient = np.empty(n)
    hessian = np.empty((n, n))
    for i in range(n):
        hi = steps[i]
        fp = fun(periodic_point(point + hi * basis[i]))
        fm = fun(periodic_point(point - hi * basis[i]))
        gradient[i] = (fp - fm) / (2.0 * hi)
        hessian[i, i] = (fp - 2.0 * f0 + fm) / hi**2
        for j in range(i):
            hj = steps[j]
            fpp = fun(periodic_point(point + hi * basis[i] + hj * basis[j]))
            fpm = fun(periodic_point(point + hi * basis[i] - hj * basis[j]))
            fmp = fun(periodic_point(point - hi * basis[i] + hj * basis[j]))
            fmm = fun(periodic_point(point - hi * basis[i] - hj * basis[j]))
            value = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
            hessian[i, j] = hessian[j, i] = value
    return gradient, hessian


def local_optimize_periodic(
    fun, start: np.ndarray, maximize: bool, bounds: list[tuple[float, float]]
) -> tuple[np.ndarray, float]:
    sign = -1.0 if maximize else 1.0

    def wrapped(x: np.ndarray) -> float:
        return sign * fun(periodic_point(x))

    result = minimize(
        wrapped,
        np.asarray(start, dtype=float),
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-12},
    )
    point = periodic_point(result.x)
    return point, fun(point)


def run(ordering: str, output_dir: Path) -> dict:
    calc = ModeNonlocalMagic(ordering)
    data = ORDERINGS[ordering]
    experimental = np.r_[data["exp_deg"], data["delta_deg"]]
    # Standard PMNS fundamental domain.  Do not impose a special first-octant
    # restriction on theta12; all three mixing angles are treated uniformly.
    bounds = [(0.0, 90.0), (0.0, 90.0), (0.0, 90.0), (0.0, 360.0)]

    gradient, hessian = finite_derivatives(
        calc, experimental, np.array([0.05, 0.05, 0.05, 0.25])
    )
    eigenvalues = np.linalg.eigvalsh(hessian)
    local_max_point, local_max_value = local_optimize_periodic(
        calc, experimental, True, bounds
    )
    local_min_point, local_min_value = local_optimize_periodic(
        calc, experimental, False, bounds
    )

    broad_max = differential_evolution(
        lambda x: -calc(x), bounds, seed=1301, popsize=15, maxiter=90, polish=True
    )
    broad_min = differential_evolution(
        calc, bounds, seed=1302, popsize=15, maxiter=90, polish=True
    )
    # Trivial mixing makes the evolution diagonal in flavor space.  Every
    # transition probability is then 0 or 1, so the mode non-local magic is
    # exactly zero.  Include this analytic candidate because a stochastic
    # optimizer need not land exactly on the zero-dimensional boundary.
    analytic_zero = np.array([0.0, 0.0, 0.0, 0.0])
    if calc(analytic_zero) <= broad_min.fun:
        broad_min_point = analytic_zero
        broad_min_value = calc(analytic_zero)
    else:
        broad_min_point = periodic_point(broad_min.x)
        broad_min_value = float(broad_min.fun)

    delta_axis = np.linspace(0.0, 360.0, 361)
    delta_values = np.array(
        [calc(np.r_[data["exp_deg"], delta]) for delta in delta_axis]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / f"{ordering.lower()}_mode_nonlocal_delta_scan.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(delta_axis, delta_values, color="#005a8d", lw=1.8)
    ax.axvline(data["delta_deg"], color="#b51f2e", ls="--", lw=1.2, label="input best fit")
    ax.scatter(
        [data["delta_deg"]], [calc(experimental)], color="#b51f2e", s=28, zorder=3
    )
    ax.set_xlim(0.0, 360.0)
    ax.set_xlabel(r"$\delta_{\rm CP}$ (deg)")
    ax.set_ylabel("average flavor-mode non-local magic")
    ax.set_title(f"{ordering}: fixed experimental mixing angles")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    result = {
        "ordering": ordering,
        "mass_splitting_input": {
            "dm21_eV2": DM21,
            "dm3ell_eV2": data["dm3ell"],
            "dm31_for_propagation_eV2": data["dm31"],
            "dm3ell_convention": "dm31 for NO; dm32 for IO",
        },
        "settings": calc.settings,
        "parameter_order": ["theta12_deg", "theta13_deg", "theta23_deg", "delta_cp_deg"],
        "experimental_point": experimental.tolist(),
        "experimental_value": calc(experimental),
        "gradient_per_degree": gradient.tolist(),
        "hessian_per_degree2": hessian.tolist(),
        "hessian_eigenvalues": eigenvalues.tolist(),
        "is_stationary_at_tolerance_1e-5_per_degree": bool(np.max(np.abs(gradient)) < 1e-5),
        "local_max_from_experiment": {
            "point": local_max_point.tolist(),
            "value": local_max_value,
            "experimental_to_peak_ratio": calc(experimental) / local_max_value,
        },
        "local_min_from_experiment": {
            "point": local_min_point.tolist(),
            "value": local_min_value,
        },
        "broad_search": {
            "disclaimer": "Differential-evolution result, not a proof of global optimality.",
            "max": {"point": periodic_point(broad_max.x).tolist(), "value": float(-broad_max.fun)},
            "min": {"point": broad_min_point.tolist(), "value": broad_min_value},
        },
        "fixed_experimental_angles_delta_scan": {
            "minimum": {
                "delta_deg": float(delta_axis[np.argmin(delta_values)]),
                "value": float(np.min(delta_values)),
            },
            "maximum": {
                "delta_deg": float(delta_axis[np.argmax(delta_values)]),
                "value": float(np.max(delta_values)),
            },
        },
        "figure": str(figure_path),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordering", choices=["NO", "IO", "both"], default="NO")
    parser.add_argument("--output-dir", type=Path, default=Path("note_outputs"))
    args = parser.parse_args()
    orderings = ["NO", "IO"] if args.ordering == "both" else [args.ordering]
    results = [run(ordering, args.output_dir) for ordering in orderings]
    output = results[0] if len(results) == 1 else results
    path = args.output_dir / "mode_nonlocal_4d_results.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
