# Numerical validation: phase-averaged resource landscape

- Date: 2026-08-26
- Target: `entropy/phase_averaged_resource_landscape.py`
- Numerical record: `entropy/note_outputs/phase_averaged_resource_landscape.json`
- Status: **VERIFIED for the stated local-extremum and quadrature-convergence claims**
- Scope boundary: this validation does not claim that the listed extrema exhaust all extrema in the full PMNS domain.

## Computation catalog

| Observable | Method | Numerical controls | Expected behavior | Cost |
| --- | --- | --- | --- | --- |
| Complete 12-state qutrit stabilizer Renyi entropy | Tensor-product periodic trapezoidal quadrature on independent propagation phases, followed by bounded local maximization | (N=61,81,101) nodes per phase; (N^2) torus points | Spectral convergence for the smooth periodic integrand until floating-point saturation | (O(12\times9\times N^2)) per objective call |
| Encoded probability-only nonlocal functional | Same phase-torus quadrature, averaged over all nine ordered flavor transitions; bounded local maximization on the exact δ=180° symmetry section | (N=61,81,101) | Spectral convergence until floating-point saturation | (O(9N^2)) per objective call |
| Gradients and Hessians | Centered finite differences at the (N=101) extrema | Steps ((0.02,0.02,0.02,0.05)^°) | Vanishing gradient and negative-definite Hessian at a strict local maximum | 33 objective calls per functional |

The phase grid is (2\pi j/N), (j=0,\ldots,N-1), independently for \(\phi_{21}\) and \(\phi_{31}\). The endpoint is excluded, so no quadrature node is double counted. This is a (U(1)^2) Haar average and contains no mass-splitting or ordering input.

## Benchmarks and invariants

| Check | Result | Tolerance | Verdict |
| --- | ---: | ---: | --- |
| Stabilizer (M_2) at identity evolution | max |(M_2)| = (8.08\times10^{-16}) | (10^{-12}) | Pass |
| Qutrit Pauli pure-state identity | max |\(\sum_P|\langle P\rangle|^2-3\)| = (1.33\times10^{-15}) | (10^{-12}) | Pass |
| Encoded nonlocal functional at identity evolution | (0) | (10^{-14}) | Pass |
| PMNS unitarity | max residual (8.71\times10^{-17}) | (10^{-12}) | Pass |
| Transition-probability row and column sums | max residual (6.66\times10^{-16}) | (10^{-12}) | Pass |
| Qutrit conjugation orbit | objective spread (1.11\times10^{-16}) | (10^{-12}) | Pass |
| Nonlocal four-point symmetry suborbit | objective spread (0) | (10^{-12}) | Pass |

## Convergence

| (N) | Qutrit maximum ((\theta_{12},\theta_{13},\theta_{23},\delta)) [deg] | Qutrit value | Nonlocal maximum [deg] | Nonlocal value |
| ---: | --- | ---: | --- | ---: |
| 61 | (35.62219361, 12.55198850, 54.87847648, 215.95945719) | 0.4675787662996502 | (35.90306207, 11.98434392, 54.09693745, 180) | 0.1598843609003754 |
| 81 | (35.62219360, 12.55198848, 54.87847647, 215.95945718) | 0.4675787662996501 | (35.90306207, 11.98434392, 54.09693745, 180) | 0.1598843609003754 |
| 101 | (35.62219360, 12.55198848, 54.87847647, 215.95945718) | 0.4675787662996502 | (35.90306207, 11.98434392, 54.09693745, 180) | 0.1598843609003754 |

The largest objective change relative to (N=101) is (5.55\times10^{-17}) for qutrit SRE and (2.78\times10^{-17}) for the nonlocal functional. The largest coordinate drift is (2.44\times10^{-8}) degrees. The refinements have reached floating-point saturation, so a Richardson order is not numerically identifiable. **Convergence grade: A** for a (10^{-12}) objective tolerance.

## Local-maximum validation

At the qutrit point, the gradient norm is (2.72\times10^{-9}) per degree and the Hessian eigenvalues are

\[
(-2.7482,-2.2598,-1.3147,-0.02904)\times10^{-4}\;\mathrm{deg}^{-2}.
\]

At the nonlocal point, the gradient norm is (3.08\times10^{-9}) per degree and the Hessian eigenvalues are

\[
(-5.1268,-3.6261,-1.4610,-0.02872)\times10^{-4}\;\mathrm{deg}^{-2}.
\]

Both Hessians are strictly negative definite. For each functional, 32 deterministic random directions at radii (0.01^°), (0.05^°), and (0.20^°) were evaluated; every neighbor lay below the corresponding center. Exact symmetry partners reproduce the objective to (1.11\times10^{-16}) or better.

## Error budget

| Source | Estimate | Reducible? |
| --- | --- | --- |
| Phase quadrature | (<5.6\times10^{-17}) from (N=61,81,101) comparison | Already at floating-point floor |
| Local optimization | gradient norms (<3.1\times10^{-9}) per degree; coordinate refinement drift (<2.5\times10^{-8}) degrees | Yes, but immaterial at quoted precision |
| Finite-difference diagnostics | Step sizes recorded in JSON; affects derivative diagnostics, not objective values | Yes |
| Floating point | Symmetry and invariant residuals (0) to (1.3\times10^{-15}) | Limited |
| Statistical | None; deterministic quadrature | Not applicable |
| Model/measure choice | Independent phase Haar average differs from a finite (L/E) trajectory average | This is the stated observable, not a numerical error |
| Global completeness | Only the specified branches and their exact symmetry partners were verified | Requires a separate global catalogue if claimed |

The dominant limitation is interpretive scope, not discretization: the computation establishes strict local extrema of the explicitly defined phase-Haar observables but does not by itself supply a physical mechanism or a proof of global uniqueness.

## > Next Up

- Use `entropy/note_outputs/final/phase_averaged_resource_landscape.pdf` as the manuscript figure.
- Use `entropy/note_outputs/phase_averaged_resource_landscape.json` as the sole source for quoted coordinates and distances.
- Run `$gpd-verify-work entropy/phase_averaged_resource_landscape.py` only if a broader global-extremum claim is added.
