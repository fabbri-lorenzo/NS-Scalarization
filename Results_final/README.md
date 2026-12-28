# Results of the paper

Figures of the paper and the tables behind them, made with the code in this repository.

| Fig. | File | Shows |
|---|---|---|
| 1 | `EMG/QM_vs_xi_EMG.png` | Q/M against ξ, for λ = 0, 1e-105, 1e-70 and 1e-60 |
| 2 | `EMG/QM_vs_lambda_xi100.png` | Q/M against λ, at ξ = 100 |
| 3 | `EMG/sigma_compare_param.pdf` | σ(r) for λ = 0 and 1e-60, at ξ = 100 |
| 4 | `EMG/sigma_xi100.png` | σ(r) up to 300 km for λ = 0, at ξ = 100 |
| 5 | `EMG/sigma_tail_large_r.png` | Charge along the quartic tail, for λ = 1e-60 |
| 6 | `ULA/QM_vs_xi_ULA.pdf` | Q/M against ξ, for μ = 0, 1e-20 and 1e-12 eV |
| 7 | `ULA/sigma_compare_param.pdf` | σ(r) for the same values of μ, at ξ = 100 |
| 8 | `ULA/sigma_tail_massive.png` | Tail of σ(r) for μ = 1e-12 eV, at ξ = 100 |
| 9 | `mass_vs_rho0.png` | GR mass against central density |

To draw them again (about a minute), run this from the root of the repository:

```bash
python Results_final/paper_figures.py
```

## Tables

Figs. 1, 2 and 6 are drawn from the tables in `EMG/scan` and `ULA/scan`, in the format of
`sz_scan.py`. The folder `L` is the light star (ρ₀ = 8.1e17 kg/m³) and `H` the heavy one
(ρ₀ = 2.2e18 kg/m³).

- The ξ scans go from -10 to 10 in steps of 0.25. The λ scan covers λ = 0 and 1e-80 to 1e-50,
  with one value every two decades.
- There is one row per solution, or a single row with `scalarized = 0` if there are none.
- The charge is defined by σ/M_Pl = Q/r. For λ ≠ 0 it depends on the radius, and the tables
  give its value at 250 km.

Three scans are not in the figures: λ = 1e-80 and μ = 1e-15 eV, which agree with λ = μ = 0
within 0.1%, and μ = 1e-10 eV, which has no scalarized solutions.
