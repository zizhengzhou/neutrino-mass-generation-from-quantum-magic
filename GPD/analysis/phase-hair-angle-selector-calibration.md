# Phase-Haar angle-selector calibration

## Scope

The input catalogue contains 23 validated interior qutrit maximum families after the strict Hessian gate. For each three-angle reference, the selector minimizes Euclidean distance over every angle projection of each family's complete catalogue symmetry orbit. The CP phase is not read until after the family is selected.

The Monte Carlo fractions below are measures of the selector's Voronoi cells under the stated reference distributions. They are neither experimental likelihoods nor p-values.

## Reference measures

1. **Independent uniform degrees:** $\theta_{12},\theta_{13},\theta_{23}\sim U(0,90^\circ)$ independently.
2. **Haar $U(3)$ angles:** after integrating the unphysical phases and the CP phase, the standard-chart factor is $d(\sin^2\theta_{12})\,d(\sin^2\theta_{23})\,d(\cos^4\theta_{13})$. We therefore draw independent $x_{12},x_{23},y_{13}\sim U(0,1)$ and set $\theta_{12}=\arcsin\sqrt{x_{12}}$, $\theta_{23}=\arcsin\sqrt{x_{23}}$, and $\theta_{13}=\arccos(y_{13}^{1/4})$.

Each measure uses 1,000,000 references. The base seed is `20260826`; independent streams use the seeds recorded in the JSON.

## Threshold result

The post-selection event is $d_{\rm NO}\le 3.959457^\circ$ and $d_{\rm IO}\ge 58.040543^\circ$, where each phase distance is minimized over the selected family's complete phase orbit.

| Reference measure | Hits | Fraction | Wilson 95% interval |
|---|---:|---:|---:|
| independent uniform degrees | 246,178/1,000,000 | 0.246178 | [0.245335, 0.247023] |
| Haar U(3) PMNS-angle measure | 255,647/1,000,000 | 0.255647 | [0.254793, 0.256503] |

The threshold is satisfied by catalogue families `[1, 8, 12, 15]`, not by family 12 alone. The reported hit count is the sum of their selected-reference counts. Since phase distances are fixed at family level, the JSON stores the per-reference outcomes without loss as selected-family counts paired with each family's two phase distances.

## Correlated-pair calibration

The observed NuFIT angle displacement is $\Delta_{\rm NO\to IO}=(0,0.03,4.61)^\circ$. For each first reference we form a second reference at the translated point and retain the pair only when both points remain in the standard chart. The joint event requires the two references to select the same family and that family to pass the phase-distance thresholds. The same-family fraction is shown separately as the pairing baseline.

Two sensitivity designs accompany the observed displacement: the reversed $-\Delta$ translation and two independent references from the same measure.

| Pair design | Reference measure | Retained / drawn | Same family (95% Wilson) | Same family + phase contrast (95% Wilson) |
|---|---|---:|---:|---:|
| +Delta (NO to IO) | independent uniform degrees | 948,196/1,000,000 | 0.816454 [0.815673, 0.817231] | 0.192179 [0.191387, 0.192973] |
| +Delta (NO to IO) | Haar U(3) PMNS-angle measure | 993,793/1,000,000 | 0.768462 [0.767631, 0.769290] | 0.192534 [0.191760, 0.193310] |
| -Delta (IO to NO) | independent uniform degrees | 948,633/1,000,000 | 0.815421 [0.814639, 0.816200] | 0.192016 [0.191225, 0.192810] |
| -Delta (IO to NO) | Haar U(3) PMNS-angle measure | 993,524/1,000,000 | 0.767585 [0.766753, 0.768414] | 0.192499 [0.191725, 0.193275] |
| independent pair | independent uniform degrees | 1,000,000/1,000,000 | 0.061263 [0.060795, 0.061735] | 0.017470 [0.017215, 0.017729] |
| independent pair | Haar U(3) PMNS-angle measure | 1,000,000/1,000,000 | 0.068562 [0.068068, 0.069059] | 0.024156 [0.023857, 0.024459] |

These pair fractions use valid-pair counts as their denominators. They quantify the frozen selector under the stated pair constructions and have no experimental significance interpretation.

## Experimental angle references

The NuFIT 6.1 NO and IO angle triplets select the same family in Euclidean degrees: **True** (family `12`). The historical angle-only anchor also selects it: **True**.

In the unscaled angle metric, the shared family is closer to the IO triplet (8.209 degrees) than to the NO triplet (12.378 degrees). Thus the angle selector identifies a common branch but does not itself prefer NO; the NO/IO contrast arises only in the withheld CP coordinate.

For ordering $O$, the asymmetric standardized metric is $d_{\sigma,O}^2=\min_{\rm orbit}\sum_i[(\theta_i-\theta_i^{\rm ref})/\sigma_{O,i}^{\pm}]^2$, using the lower or upper marginal NuFIT 1-sigma half-width according to the sign of the displacement. The common metric uses the mean symmetric half-widths, `[0.41499999999999915, 0.11000000000000032, 0.8500000000000014]` degrees. These rescalings test the family ranking only; marginal intervals are not a covariance matrix. Standardized distances in the table are dimensionless.

| Reference | Metric | Selected family | Distance | Runner-up family | Runner-up distance |
|---|---|---:|---:|---:|---:|
| NuFIT_6.1_NO | Euclidean degrees | 12 | 12.378334 | 29 | 15.716130 |
| NuFIT_6.1_NO | NO asymmetric NuFIT 1sigma angle scale | 12 | 37.988710 | 29 | 102.224876 |
| NuFIT_6.1_NO | common symmetric NuFIT 1sigma angle scale | 12 | 38.519793 | 29 | 102.314030 |
| NuFIT_6.1_IO | Euclidean degrees | 12 | 8.209376 | 29 | 15.869166 |
| NuFIT_6.1_IO | IO asymmetric NuFIT 1sigma angle scale | 12 | 37.005228 | 29 | 101.994877 |
| NuFIT_6.1_IO | common symmetric NuFIT 1sigma angle scale | 12 | 36.686258 | 29 | 102.088293 |
| historical_angle_anchor | Euclidean degrees | 12 | 7.352725 | 29 | 16.423764 |
| historical_angle_anchor | common symmetric NuFIT 1sigma angle scale | 12 | 37.128506 | 29 | 102.983708 |

Family `12` has phase orbit `[144.040937160331, 215.959062839669]` degrees, with $d_{\rm NO}=3.959063^\circ$ and $d_{\rm IO}=58.040937^\circ$ at the production catalogue resolution.

## Family selection shares

| Family | $d_{\rm NO}$ | $d_{\rm IO}$ | Uniform degrees | Haar U(3) | Passes thresholds |
|---:|---:|---:|---:|---:|:---:|
| 0 | 102.667310 | 40.667310 | 0.024251 | 0.078561 | no |
| 1 | 3.410059 | 65.410059 | 0.072938 | 0.014617 | yes |
| 4 | 95.392906 | 33.392906 | 0.050282 | 0.032150 | no |
| 5 | 41.432461 | 20.567539 | 0.050730 | 0.076698 | no |
| 6 | 61.007710 | 0.992290 | 0.028878 | 0.024558 | no |
| 7 | 33.064447 | 28.935553 | 0.036889 | 0.006060 | no |
| 8 | 3.868340 | 58.131660 | 0.082363 | 0.090833 | yes |
| 9 | 11.345350 | 50.654650 | 0.039462 | 0.083340 | no |
| 10 | 76.863988 | 14.863988 | 0.095806 | 0.095531 | no |
| 11 | 40.616506 | 21.383494 | 0.053503 | 0.057393 | no |
| 12 | 3.959063 | 58.040937 | 0.069665 | 0.124107 | yes |
| 13 | 14.769640 | 47.230360 | 0.008879 | 0.008700 | no |
| 14 | 21.807535 | 83.807535 | 0.016424 | 0.061720 | no |
| 15 | 3.298156 | 58.701844 | 0.021212 | 0.026090 | yes |
| 16 | 50.964463 | 11.035537 | 0.022969 | 0.009219 | no |
| 18 | 108.015157 | 46.015157 | 0.011738 | 0.017173 | no |
| 19 | 50.914321 | 11.085679 | 0.075420 | 0.022652 | no |
| 20 | 75.928376 | 13.928376 | 0.095579 | 0.016007 | no |
| 21 | 98.223486 | 36.223486 | 0.011984 | 0.053348 | no |
| 22 | 4.456328 | 66.456328 | 0.023663 | 0.012703 | no |
| 23 | 113.092664 | 51.092664 | 0.022130 | 0.023656 | no |
| 24 | 122.279132 | 60.279132 | 0.071375 | 0.013127 | no |
| 29 | 31.997252 | 93.997252 | 0.013860 | 0.051757 | no |

## Interpretation

The event occupies 24.6% under independent uniform angles and 25.6% under the Haar U(3) angle measure. An outcome selected for roughly one reference in four is not a low-occupancy feature under either measure. For the observed NO-to-IO displacement, the same-family baselines are 81.6% and 76.8%, while the joint phase-contrast fractions are 19.2% and 19.3%. The pair calibration therefore also does not support a rarity claim.

The conclusion is conditional on the finite production catalogue, its stated symmetry identification, the angle-only nearest-family rule, and the two explicit reference measures. It does not assign probabilities to the measured PMNS parameters.

## Reproducibility

- Catalogue SHA-256: `3114ac1a51b8a9df1abee2564ba5e4ab8b4517ea994b3139978047e7d3679bef`
- NuFIT input SHA-256: `1309b8ad68bb1361299d39610fef9c9ff4c1104eb7ddee5cab94a1b2ed064f62`
- Sample count check: uniform `1000000`, Haar `1000000`.

## > Next Up

- Use the measured occupancies only with their explicit reference measures.
- Keep the CP phase withheld from any future modification of the branch selector.
