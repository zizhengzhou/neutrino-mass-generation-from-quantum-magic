"""Independent checks for the qutrit-neutrino magic calculation.

The phase convention is
    exp[-i Delta m^2 L / (2 E)] = exp[-i 2 * 1.267 Delta m^2 L(km)/E(GeV)].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize


INPUTS_PATH = Path(__file__).with_name("references") / "nufit_61_parameters.json"
NUFIT_INPUTS = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))
DM21 = float(NUFIT_INPUTS["dm21"])
HALF_PHASE_COEFFICIENT = 1.2669325
ORDERINGS = {
    ordering: {
        # NuFIT uses dm3ell = dm31 for NO and dm32 for IO.  The evolution
        # operator below is written with dm31, so convert the IO input once.
        "dm3ell": float(values["dm3ell"]),
        "dm31": float(values["dm3ell"] if ordering == "NO" else values["dm3ell"] + DM21),
        "dm3ell_3sigma": np.asarray(values["dm3ell_3sigma"], dtype=float),
        "delta_deg": float(values["best_fit"][3]),
        "exp_deg": np.asarray(values["best_fit"][:3], dtype=float),
        "best_fit": np.asarray(values["best_fit"], dtype=float),
        "one_sigma": np.asarray(values["one_sigma"], dtype=float),
        "three_sigma": np.asarray(values["three_sigma"], dtype=float),
    }
    for ordering, values in NUFIT_INPUTS["orderings"].items()
}

LOCAL_OPTIMIZER_OPTIONS = {
    "maxiter": 900,
    "ftol": 1e-14,
    "gtol": 2e-9,
    "maxls": 50,
}


def qutrit_data() -> tuple[np.ndarray, np.ndarray]:
    omega = np.exp(2j * np.pi / 3)
    z_op = np.diag([1, omega, omega**2])
    x_op = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex)
    paulis = np.array(
        [np.linalg.matrix_power(x_op, a) @ np.linalg.matrix_power(z_op, b)
         for a in range(3) for b in range(3)]
    )
    basis = np.eye(3, dtype=complex)
    r = 1 / np.sqrt(3)
    states = [
        basis[:, 0], basis[:, 1], basis[:, 2],
        r * np.array([1, 1, 1]),
        r * np.array([1, omega, omega**2]),
        r * np.array([1, omega**2, omega]),
        r * np.array([1, 1, omega]),
        r * np.array([1, omega, 1]),
        r * np.array([1, omega**2, omega**2]),
        r * np.array([1, 1, omega**2]),
        r * np.array([1, omega, omega]),
        r * np.array([1, omega**2, 1]),
    ]
    return paulis, np.asarray(states).T


PAULIS, STABILIZERS = qutrit_data()


def pmns(theta_rad: np.ndarray, delta_deg: float) -> np.ndarray:
    t12, t13, t23 = theta_rad
    s12, s13, s23 = np.sin(theta_rad)
    c12, c13, c23 = np.cos(theta_rad)
    phase = np.exp(1j * np.deg2rad(delta_deg))
    return np.array([
        [c12 * c13, s12 * c13, s13 * np.conj(phase)],
        [-s12 * c23 - c12 * s23 * s13 * phase,
         c12 * c23 - s12 * s23 * s13 * phase, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * phase,
         -c12 * s23 - s12 * c23 * s13 * phase, c23 * c13],
    ])


class MagicAverage:
    def __init__(
        self,
        ordering: str,
        lmax_km: float = 200_000.0,
        steps: int = 2401,
        energy_gev: float = 1.0,
        amplitude_phase_factor: float = 2.0,
        dm31_override: float | None = None,
    ) -> None:
        data = ORDERINGS[ordering]
        self.delta_deg = data["delta_deg"]
        grid = np.linspace(0.0, lmax_km, steps)
        dm31 = data["dm31"] if dm31_override is None else float(dm31_override)
        coeff = amplitude_phase_factor * HALF_PHASE_COEFFICIENT / energy_gev
        self.phases = np.exp(
            -1j * coeff * np.array([0.0, DM21, dm31])[:, None] * grid[None, :]
        )
        self.settings = {
            "lmax_km": lmax_km,
            "steps": steps,
            "energy_gev": energy_gev,
            "amplitude_phase_factor": amplitude_phase_factor,
            "half_phase_coefficient": HALF_PHASE_COEFFICIENT,
            "dm31_eV2": dm31,
        }

    def values(self, theta_deg: np.ndarray) -> np.ndarray:
        u = pmns(np.deg2rad(theta_deg), self.delta_deg)
        mass_initial = u.conj().T @ STABILIZERS
        flavor_states = np.einsum("ij,jk,jl->ikl", u, mass_initial, self.phases, optimize=True)
        expectations = np.einsum(
            "ikl,pij,jkl->pkl", flavor_states.conj(), PAULIS, flavor_states, optimize=True
        )
        sums = np.sum(np.abs(expectations) ** 4, axis=0) / 3.0
        return -np.log(np.clip(sums, 1e-15, None)) / np.log(3.0)

    def __call__(self, theta_deg: np.ndarray) -> float:
        return float(np.mean(self.values(np.asarray(theta_deg))))


def finite_derivatives(fun, point: np.ndarray, h: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    point = np.asarray(point, dtype=float)
    n = len(point)
    f0 = fun(point)
    grad = np.empty(n)
    hessian = np.empty((n, n))
    eye = np.eye(n)
    for i in range(n):
        fp, fm = fun(point + h * eye[i]), fun(point - h * eye[i])
        grad[i] = (fp - fm) / (2 * h)
        hessian[i, i] = (fp - 2 * f0 + fm) / h**2
        for j in range(i):
            fpp = fun(point + h * eye[i] + h * eye[j])
            fpm = fun(point + h * eye[i] - h * eye[j])
            fmp = fun(point - h * eye[i] + h * eye[j])
            fmm = fun(point - h * eye[i] - h * eye[j])
            hessian[i, j] = hessian[j, i] = (fpp - fpm - fmp + fmm) / (4 * h**2)
    return grad, hessian


def run(ordering: str, output_dir: Path, global_search: bool) -> dict:
    exp = ORDERINGS[ordering]["exp_deg"]
    calc = MagicAverage(ordering)

    stabilizer_magic = MagicAverage(ordering, lmax_km=0.0, steps=1)(np.zeros(3))
    convergence = []
    for factor in (1.0, 2.0):
        for lmax in (200_000.0, 500_000.0, 1_000_000.0):
            steps = round(lmax / 100.0) + 1
            value = MagicAverage(
                ordering, lmax_km=lmax, steps=steps, amplitude_phase_factor=factor
            )(exp)
            convergence.append({"phase_factor": factor, "lmax_km": lmax, "steps": steps, "magic": value})

    grad, hessian = finite_derivatives(calc, exp)
    eigvals = np.linalg.eigvalsh(hessian)
    bounds = [(0.0, 45.0), (0.0, 90.0), (0.0, 90.0)]
    local_min = minimize(
        calc,
        exp,
        method="L-BFGS-B",
        bounds=bounds,
        options=LOCAL_OPTIMIZER_OPTIONS,
    )
    local_max = minimize(
        lambda x: -calc(x),
        exp,
        method="L-BFGS-B",
        bounds=bounds,
        options=LOCAL_OPTIMIZER_OPTIONS,
    )
    max_gradient, max_hessian = finite_derivatives(calc, local_max.x)
    max_hessian_eigenvalues = np.linalg.eigvalsh(max_hessian)

    broad_results = None
    if global_search:
        gmin = differential_evolution(calc, bounds, seed=2509, popsize=10, maxiter=45, polish=True)
        gmax = differential_evolution(lambda x: -calc(x), bounds, seed=2510, popsize=10, maxiter=45, polish=True)
        rng = np.random.default_rng(2509)
        starts = np.vstack([
            exp,
            np.zeros(3),
            np.array([45.0, 90.0, 90.0]),
            rng.uniform([0.0, 0.0, 0.0], [45.0, 90.0, 90.0], size=(16, 3)),
        ])
        minima = [gmin, local_min]
        maxima = [gmax, local_max]
        minima.extend(
            minimize(
                calc,
                x,
                method="L-BFGS-B",
                bounds=bounds,
                options=LOCAL_OPTIMIZER_OPTIONS,
            )
            for x in starts
        )
        maxima.extend(
            minimize(
                lambda z: -calc(z),
                x,
                method="L-BFGS-B",
                bounds=bounds,
                options=LOCAL_OPTIMIZER_OPTIONS,
            )
            for x in starts
        )
        best_min = min(minima, key=lambda result: result.fun)
        best_max = min(maxima, key=lambda result: result.fun)
        broad_results = {
            "disclaimer": "Best points found by differential evolution plus multistart local searches; not a proof of global optimality.",
            "min": {"angles_deg": best_min.x.tolist(), "magic": float(best_min.fun)},
            "max": {"angles_deg": best_max.x.tolist(), "magic": float(-best_max.fun)},
        }

    labels = [r"$\theta_{12}$", r"$\theta_{13}$", r"$\theta_{23}$"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
    profiles = []
    for i, ax in enumerate(axes):
        lo = max(0.0, exp[i] - 20.0)
        hi = min(bounds[i][1], exp[i] + 20.0)
        x = np.linspace(lo, hi, 241)
        y = np.empty_like(x)
        for j, value in enumerate(x):
            point = exp.copy()
            point[i] = value
            y[j] = calc(point)
        profiles.append({
            "angle": labels[i],
            "scan_min_deg": float(x[np.argmin(y)]),
            "scan_max_deg": float(x[np.argmax(y)]),
            "scan_min_magic": float(np.min(y)),
            "scan_max_magic": float(np.max(y)),
        })
        ax.plot(x, y, color="#005a8d", lw=1.8)
        ax.axvline(exp[i], color="#b51f2e", ls="--", lw=1.2, label="experimental")
        ax.scatter([exp[i]], [calc(exp)], color="#b51f2e", s=25, zorder=3)
        ax.set_xlabel(labels[i] + " (deg)")
        ax.set_ylabel(r"$\langle M_2\rangle_L$")
        ax.grid(alpha=0.22)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{ordering}: one-dimensional profiles through the experimental point")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / f"{ordering.lower()}_experimental_profiles.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    result = {
        "ordering": ordering,
        "experimental_angles_deg": exp.tolist(),
        "mass_splitting_input": {
            "dm21_eV2": DM21,
            "dm3ell_eV2": ORDERINGS[ordering]["dm3ell"],
            "dm31_for_propagation_eV2": ORDERINGS[ordering]["dm31"],
            "dm3ell_convention": "dm31 for NO; dm32 for IO",
        },
        "settings": calc.settings,
        "local_optimizer": {
            "method": "L-BFGS-B",
            **LOCAL_OPTIMIZER_OPTIONS,
        },
        "experimental_magic": calc(exp),
        "stabilizer_zero_check": stabilizer_magic,
        "gradient_per_degree": grad.tolist(),
        "hessian_per_degree2": hessian.tolist(),
        "hessian_eigenvalues": eigvals.tolist(),
        "is_stationary_at_tolerance_1e-5_per_degree": bool(np.max(np.abs(grad)) < 1e-5),
        "local_min_from_experiment": {"angles_deg": local_min.x.tolist(), "magic": float(local_min.fun)},
        "local_max_from_experiment": {
            "angles_deg": local_max.x.tolist(),
            "magic": float(-local_max.fun),
            "gradient_per_degree": max_gradient.tolist(),
            "gradient_norm_per_degree": float(np.linalg.norm(max_gradient)),
            "hessian_eigenvalues_per_degree2": max_hessian_eigenvalues.tolist(),
        },
        "profiles": profiles,
        "convergence": convergence,
        "broad_search": broad_results,
        "figure": str(figure_path),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordering", choices=["NO", "IO", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("note_outputs"))
    parser.add_argument("--global-search", action="store_true")
    args = parser.parse_args()
    orderings = ["NO", "IO"] if args.ordering == "both" else [args.ordering]
    results = [run(ordering, args.output_dir, args.global_search) for ordering in orderings]
    output = results[0] if len(results) == 1 else results
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "neutrino_magic_results.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
