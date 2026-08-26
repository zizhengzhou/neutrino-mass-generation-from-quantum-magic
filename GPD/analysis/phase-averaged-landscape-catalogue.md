# Phase-Haar global landscape catalogue

- Target: `entropy/phase_averaged_landscape_catalogue.py`
- Discovery: 256 deterministic Sobol starts plus 8 non-data chart anchors.
- Refinement: independent phase torus, N=61 nodes per phase.
- Scope: repeated numerical extrema, not an analytic completeness proof.

## Catalogue counts

- Qutrit families: 205 total (40 maxima, 165 minima).
- Encoded nonlocal families: 229 total (36 maxima, 193 minima).
- Each family stores its explicit conjugate or row/column-exchange orbit and orbit-value residual.
- Strict validated interior qutrit maxima: 23.
- Strict validated interior nonlocal maxima: 5.

## Angle-only selection

The selector uses only the three mixing angles. The CP phase is absent from the distance and is inspected only after a qutrit family is fixed. We call this **angle-only selection**.

- NuFIT_6.1_NO: family 12 ranks 1/23 at d3=12.378334 deg; next=15.716130 deg; margin=3.337796 deg; phase orbit read afterward is [144.0409371603, 215.9590628397].
- NuFIT_6.1_IO: family 12 ranks 1/23 at d3=8.209376 deg; next=15.869166 deg; margin=7.659790 deg; phase orbit read afterward is [144.0409371603, 215.9590628397].
- historical_anchor: family 12 ranks 1/23 at d3=7.352725 deg; next=16.423764 deg; margin=9.071038 deg; phase orbit read afterward is [144.0409371603, 215.9590628397].
- All three angle references select the same family: **True**.
- That family is the reported qutrit orbit: **True**.
- With that qutrit family fixed, the reported nonlocal orbit ranks 1/5 at d3=1.006017 deg; next=6.435480 deg; margin=5.429462 deg.
- Angular recurrence supported: **True**.
- Across all qutrit families, the target nearest-neighbor distance ranks 2/23; the global smallest is 0.307716 deg and 2 families are at or below the target distance.
- Data-free global angular uniqueness supported: **False**.
- The reported qutrit orbit ranks 11/23 by objective value and reaches 98.788% of the highest strict-interior qutrit maximum found.
- The reported nonlocal orbit ranks 4/5 by objective value and reaches 79.504% of the highest strict-interior nonlocal maximum found.

## Cross-functional nearest-pair test

- Reported pair orbit distance: 35.973525 deg.
- Reported pair angle-only orbit distance: 1.005938 deg.
- Nearest unrestricted validated-interior 4D pair: 10.404608 deg (qutrit family 14, nonlocal family 24).
- Reported pair is nearest unrestricted full-4D pair: **False**.
- Reported pair is nearest after the fixed-qutrit angle-only comparison: **True**.

The reported pair is not the nearest cross-functional orbit pair in the data-free unrestricted full-4D comparison. It is the unique nearest by d3 among validated nonlocal maxima after fixing the qutrit family chosen by the three-angle reference.

## NuFIT diagnostics (not headline selection)

- NO: nearest retained candidate is family 12 (maximum) at 12.996051 deg; nearest strict interior extremum is 12.996051 deg; nearest strict interior maximum is 12.996051 deg.
- IO: nearest retained candidate is family 164 (minimum) at 18.284898 deg; nearest strict interior extremum is 36.862029 deg; nearest strict interior maximum is 36.862029 deg.

## Look-elsewhere phase distances

- retained_phase_sensitive_extrema, NO_212_deg: nearest phase distance = 1.952729 deg (family 28, maximum).
- retained_phase_sensitive_extrema, IO_274_deg: nearest phase distance = 0.457319 deg (family 139, minimum).
- validated_interior_phase_sensitive_extrema, NO_212_deg: nearest phase distance = 3.298156 deg (family 15, maximum).
- validated_interior_phase_sensitive_extrema, IO_274_deg: nearest phase distance = 0.992290 deg (family 6, maximum).
- validated_interior_phase_sensitive_maxima, NO_212_deg: nearest phase distance = 3.298156 deg (family 15, maximum).
- validated_interior_phase_sensitive_maxima, IO_274_deg: nearest phase distance = 0.992290 deg (family 6, maximum).
- Phase-flat policy: Families with phase-profile span <1e-9 are excluded because their returned delta coordinate is arbitrary.

## Verification

- Gradients and Hessian eigenvalues are recorded for every retained family.
- Only candidates passing the gradient, Hessian-sign, random-direction, and orbit-residual gates enter the strict-interior selector rankings.
- Orbit-value residuals test the stated exact symmetry transformations at N=61.
- Global uniqueness remains **not established** beyond the deterministic multistart coverage and stated clustering tolerances.

## > Next Up

- Use the JSON ranking, rather than the NuFIT diagnostics, when stating whether the quoted pair is intrinsically nearest.
- If a global-completeness claim is required, add a denser independent start ensemble and a chart-independent unitary-manifold search.
