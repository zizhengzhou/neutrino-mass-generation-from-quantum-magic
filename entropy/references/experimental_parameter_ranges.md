# Experimental Reference Ranges for PMNS Parameters

## Scope

This note records the experimental parameter values used only as visual reference regions in the theoretical neutrino-magic calculations. The magic extrema are obtained without imposing these ranges as constraints. The numerical values below are taken from the official NuFIT 6.1 parameter table and were retrieved on 2026-07-22 [NuFIT 6.1, 2025].

The preferred reference for the present figures is the NuFIT 6.1 analysis including the tabulated atmospheric-neutrino contributions from Super-Kamiokande and IceCube 2024. This is the lower section of the official parameter table. Normal ordering (NO) and inverted ordering (IO) are quoted relative to their respective local minima.

NuFIT labels the atmospheric splitting as $\Delta m^2_{3\ell}$: it is
$\Delta m^2_{31}$ for NO and $\Delta m^2_{32}$ for IO.  The adopted best fits
are $\Delta m^2_{21}=7.537\times10^{-5}\,\mathrm{eV}^2$,
$\Delta m^2_{3\ell}=+2.511\times10^{-3}\,\mathrm{eV}^2$ (NO), and
$\Delta m^2_{3\ell}=-2.483\times10^{-3}\,\mathrm{eV}^2$ (IO).  The
propagation code uses $\Delta m^2_{31}$ and therefore converts the IO value
to $\Delta m^2_{32}+\Delta m^2_{21}=-2.40763\times10^{-3}\,\mathrm{eV}^2$.

## Adopted Four-Parameter Reference

All angular quantities are in degrees. The notation $x^{+a}_{-b}$ denotes the reported best fit and one-standard-deviation excursions. The last column is the marginal one-dimensional $3\sigma$ interval.

### Normal Ordering

| Parameter | Best fit and $1\sigma$ | Marginal $3\sigma$ range |
|---|---:|---:|
| $\theta_{12}$ | $33.76^{+0.42}_{-0.41}$ | $32.54\rightarrow35.03$ |
| $\theta_{13}$ | $8.62^{+0.11}_{-0.11}$ | $8.26\rightarrow8.95$ |
| $\theta_{23}$ | $43.29^{+0.96}_{-0.79}$ | $41.27\rightarrow49.86$ |
| $\delta_{\rm CP}$ | $212^{+26}_{-36}$ | $125\rightarrow365$ |

### Inverted Ordering

| Parameter | Best fit and $1\sigma$ | Marginal $3\sigma$ range |
|---|---:|---:|
| $\theta_{12}$ | $33.76^{+0.42}_{-0.41}$ | $32.54\rightarrow35.03$ |
| $\theta_{13}$ | $8.65^{+0.11}_{-0.11}$ | $8.32\rightarrow8.99$ |
| $\theta_{23}$ | $47.90^{+0.73}_{-0.92}$ | $41.51\rightarrow49.83$ |
| $\delta_{\rm CP}$ | $274^{+22}_{-25}$ | $203\rightarrow335$ |

## Alternative Atmospheric-Data Choice

NuFIT 6.1 also reports a fit without the tabulated Super-Kamiokande atmospheric contribution, using the IceCube 2023 treatment. These values are not used in the current figures, but are retained here because switching between the two sections of the official table changes especially the $\theta_{23}$ and $\delta_{\rm CP}$ ranges.

| Ordering | Parameter | Best fit and $1\sigma$ | Marginal $3\sigma$ range |
|---|---|---:|---:|
| NO | $\theta_{12}$ | $33.76^{+0.42}_{-0.41}$ | $32.54\rightarrow35.03$ |
| NO | $\theta_{13}$ | $8.62^{+0.11}_{-0.11}$ | $8.27\rightarrow8.95$ |
| NO | $\theta_{23}$ | $43.27^{+1.00}_{-0.82}$ | $41.11\rightarrow50.02$ |
| NO | $\delta_{\rm CP}$ | $207^{+23}_{-20}$ | $114\rightarrow405$ |
| IO | $\theta_{12}$ | $33.76^{+0.42}_{-0.41}$ | $32.54\rightarrow35.03$ |
| IO | $\theta_{13}$ | $8.65^{+0.11}_{-0.11}$ | $8.31\rightarrow8.97$ |
| IO | $\theta_{23}$ | $48.15^{+0.75}_{-0.92}$ | $41.40\rightarrow50.21$ |
| IO | $\delta_{\rm CP}$ | $283^{+24}_{-28}$ | $202\rightarrow347$ |

## Plotting Convention

For a two-angle plane $(\theta_i,\theta_j)$, the displayed experimental box is the Cartesian product

$$
\mathcal B_{ij}^{3\sigma}
=[\theta_i^{-},\theta_i^{+}]_{3\sigma}
\times[\theta_j^{-},\theta_j^{+}]_{3\sigma}.
$$

This rectangle combines two marginal one-dimensional intervals. It is not the correlated two-dimensional $3\sigma$ confidence region published by NuFIT. It must therefore be described as a marginal-range reference box, not as a joint confidence contour or a fit constraint.

The CP phase is periodic modulo $360^\circ$. A quoted interval extending beyond $360^\circ$, such as the NO interval $114^\circ\rightarrow405^\circ$ in the alternative data treatment, represents a connected periodic interval and should be rendered as the union $[114^\circ,360^\circ]\cup[0^\circ,45^\circ]$ on a $0^\circ\leq\delta_{\rm CP}<360^\circ$ axis.

The current heat maps display only mixing-angle planes. Their undisplayed third angle and $\delta_{\rm CP}$ are fixed at the independently optimized four-dimensional magic extremum. The experimental best-fit marker and $3\sigma$ box are external references and do not enter the optimization.

## Reproducibility Rule

Future calculations should record all of the following together:

1. NuFIT release number and retrieval date.
2. Inclusion or exclusion of the tabulated Super-Kamiokande and IceCube atmospheric contributions.
3. Separate NO and IO best fits and ranges.
4. Whether a plotted region is a product of marginal intervals or a correlated multidimensional contour.
5. The periodic convention used for $\delta_{\rm CP}$.

The machine-readable copy used by the present calculation is stored in `plot_flavor_initial_state_sre.py` as `NUFIT_61` and is repeated in `note_outputs/sre_flavor_initial_state_results.json`.

## References

1. NuFIT Collaboration, *v6.1: Three-neutrino fit based on data available in November 2025*, official results page and parameter table, [NuFIT 6.1 results](http://www.nu-fit.org/?q=node/309), [parameter-range table](http://www.nu-fit.org/sites/default/files/v61.tbl-parameters.pdf), accessed 2026-07-22.
2. I. Esteban et al., *NuFit-6.0: Updated global analysis of three-flavor neutrino oscillations*, JHEP 12 (2024) 216, [arXiv:2410.05380](https://arxiv.org/abs/2410.05380), [DOI:10.1007/JHEP12(2024)216](https://doi.org/10.1007/JHEP12(2024)216).

## Provenance

This reference note was compiled with AI-assisted source retrieval. All numerical entries were transcribed from the official NuFIT 6.1 parameter table; the official table remains the citation authority for publication.
