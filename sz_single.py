"""
Entry point for solving scalarised neutron–star configurations.

This script defines the physical parameters of interest, then
constructs a parameter dictionary and dispatches the heavy lifting
to :mod:`Utils.core`.  Each star (light/heavy) is processed in a
separate process via :class:`concurrent.futures.ProcessPoolExecutor`.
The results are plotted afterwards via
``Utils.graphics_single.plotResults_multi`` using the data returned
from the solver.

Compared to the original ``sz_single.py``, the solver functions
``solve_model`` and ``run_solve_model_captured`` have been moved
into :mod:`Utils.core` for modularity.
"""

import time
import numpy as np
from itertools import repeat
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import curve_fit

from Utils.params import (
    G_N,
    M,
    SM,
    c,
    lmbda_to_SI,
    m_ev_to_SI,
    nu_ev_to_SI,
    rho0_lightS,
    rho0_heavyS,
)
from Utils.EOS import p_SLy4, rho_SLy4
from Utils.graphics_single import plotResults_multi, custom_print
from Utils.analysis import sigma_tail
from Utils.core import run_solve_model_captured

# ---------- USER DEFINED PARAMETERS ----------
# Equation of state and integration control
p_eqState = p_SLy4
rho_eqState = rho_SLy4
frac_pc = 1e-10  # Fraction of p_c to stop integration

plot_mode_count = (
    None  # Number of distinct mode numbers to plot; None plots all found modes
)

# Physical couplings
m = 1e-12  # scalar mass (eV)
lmbda = 0.0  # self–coupling (dimensionless)
nu = 0.0  # vacuum expectation value (eV)
xi = 100  # non-minimal coupling
# xi = 49000 * np.sqrt(lmbda)

# The equations are not stiff, but errors grow by up to ~1e10 between the centre
# and r_max at large lambda. BDF's step-selection noise then hides some roots.
method = "DOP853"

tail = (250_000, 300_000)  # r region to fit into, meters
n_int_points = 1000  # number of points to use for integration
n_coarse = 31  # number of points to use for coarse integration
r_max = 3e5  # radius (m) where the tail is imposed; tail_radius() increases it at large xi

# Shooting parameters
a, b = 1e-10 * M, M  # bracket for σ₀


target_shooting = [0.0]
if (lmbda != 0.0) and (nu_ev_to_SI(nu)**2 > m_ev_to_SI(m)**2 / lmbda_to_SI(lmbda)):  
    sigma_min = np.sqrt(nu_ev_to_SI(nu)**2 - m_ev_to_SI(m)**2 / lmbda_to_SI(lmbda))
    target_shooting = [abs(sigma_min), -abs(sigma_min)]
rel_cut = 1e-2


def _fit_window(r):
    """Part of the tail between tail[0] and tail[1]; r_max can be smaller for a massive field."""
    r_end = min(tail[1], r[-1])
    return (r >= r_end * tail[0] / tail[1]) & (r <= r_end)


def sigma_over_M_coulomb_tail(r_km, *, entry, **_):
    """Asymptotic sigma/M = Q/r for the mode represented by entry."""
    sol = entry.get("sol")

    def sigma_model(r, Q):
        return Q / r

    r = sol.t
    # Auto-estimate initial guess from a simple 1/r Coulomb-like fit
    mask = _fit_window(r)
    r_fit = r[mask]
    sigma_fit = sol.y[2][mask]
    sigmap_fit = sol.y[3][mask]

    Q0 = np.median(-sigmap_fit * r_fit**2)  # rough charge estimate

    # Wrap model to fix lambda
    def model_fixed_lam(r_fit, Q):
        return sigma_model(r_fit, Q)

    popt, pcov = curve_fit(
        model_fixed_lam,
        r_fit,
        sigma_fit,
        p0=Q0,
        bounds=(0.0, np.inf),
        maxfev=50_000,
    )

    scalar_charge = popt[0]
    r_m = np.asarray(r_km, dtype=float) * 1e3
    return scalar_charge / (M * r_m)


def sigma_over_M_coulomb_tail2(r_km, *, entry, **_):
    """Asymptotic sigma/M = Q/r for the mode represented by entry."""
    sol = entry.get("sol")
    r = sol.t

    # Isolate the same safe window for the simple median estimator
    mask = _fit_window(r)
    r_fit = r[mask]
    sigmap_fit = sol.y[3][mask]

    # Unbiased geometric charge estimation
    scalar_charge = np.median(-sigmap_fit * r_fit**2)
    r_m = np.asarray(r_km, dtype=float) * 1e3
    return scalar_charge / (M * r_m)


def sigma_over_M_coulomb(r_km, *, entry, **_):
    """sigma/M = Q/r with the charge returned by the solver (Q at r_bar if λ != 0)."""
    r_m = np.asarray(r_km, dtype=float) * 1e3
    return entry["scalar_charge"] * G_N / (c * c) / r_m


def sigma_over_M_quartic_tail(r_km, *, entry, lmbda, **_):
    """Quartic tail Q(r)/r, with the running charge, in the same units as sigma.png."""
    r_m = np.asarray(r_km, dtype=float) * 1e3
    return (
        sigma_tail(
            r_m,
            entry["scalar_charge"],
            entry["ADM_mass"],
            lmbda=lmbda_to_SI(lmbda),
            r_bar=entry["r_bar"],
        )
        / M
    )


def sigma_over_M_mass_tail(r_km, *, entry, m, **_):
    """Yukawa tail in the same units as sigma.png, matched to the field at tail[0].

    The charge returned by the solver is read further out, at r_max. There it is up
    to 2% smaller, because the metric makes the tail fall slightly faster than
    e^{-m r}/r.
    """
    sol = entry["sol"]
    r_bar = min(tail[0], sol.t[-1])
    unit_tail = lambda r: sigma_tail(r, 1.0, entry["ADM_mass"], m2=m_ev_to_SI(m) ** 2)
    r_m = np.asarray(r_km, dtype=float) * 1e3
    return sol.sol(r_bar)[2] / unit_tail(r_bar) * unit_tail(r_m) / M


# Optional functions to overlay on the generated plots.
#
# Each function receives r in km and must return y-values in the units of the
# selected plot:
#   "pressure" -> Pa, "mu2" -> km^-2, "sigma" -> sigma/M_Pl.
#
# Use per_entry=True when the function needs per-mode quantities such as
# scalar_charge, r_bar, ADM_mass, or the numerical solution itself.
extra_plot_functions = [
    # {
    #    "plot": "sigma",
    #    "function": sigma_over_M_coulomb_tail,
    #    "per_entry": True,
    #    "label": r"Q/r fit",
    #    "color": "tab:red",
    # },
    {
        "plot": "sigma",
        "function": sigma_over_M_coulomb_tail2,
        "per_entry": True,
        "label": r"Q/r",
        "color": "tab:blue",
    },
    # {
    #    "plot": "sigma",
    #    "function": sigma_over_M_coulomb,
    #    "per_entry": True,
    #    "label": r"Q/r",
    #    "color": "tab:blue",
    # },
    # {
    #   "plot": "sigma",
    #   "function": sigma_over_M_quartic_tail,
    #   "per_entry": True,
    #   "label": r"Q(r)/r",
    #   "color": "tab:red",
    # },
    {
        "plot": "sigma",
        "function": sigma_over_M_mass_tail,
        "per_entry": True,
        "label": r"\frac{Q}{r} e^{-\mu r}",
        "color": "tab:red",
    },
]
# extra_plot_functions = None
 

def main() -> None:
    """Run the solver for light and heavy stars and plot results."""
    # Print run header
    custom_print(
        f"\nξ = {xi:.0g} | µ = {m:.2e} eV | λ = {lmbda:.2e} | ν = {nu:.2e} eV",
        style="bold",
    )
    # Construct a parameter dictionary to be passed to the core solver
    params = {
        "p_eqState": p_eqState,
        "rho_eqState": rho_eqState,
        "frac_pc": frac_pc,
        "xi": xi,
        "m": m,
        "lmbda": lmbda,
        "nu": nu,
        "method": method,
        "a": a,
        "b": b,
        "target_shooting": target_shooting,
        "rel_cut": rel_cut,
        "max_plot_modes": plot_mode_count,
        "n_int_points": n_int_points,
        "n_coarse": n_coarse,
        "r_max": r_max,
    }
    t0 = time.perf_counter()
    jobs = [rho0_lightS]  # List of central densities for light and heavy stars
    # Launch separate processes for light and heavy stars
    results = []

    with ProcessPoolExecutor(max_workers=2) as ex:
        for label, out, ok, result in ex.map(
            run_solve_model_captured, repeat(params), jobs
        ):
            # Print logs in order
            custom_print(f"\n===== {label} star log (ok={ok}) =====", style="bold")
            print(out, end="")
            results.append((label, ok, result))
    t_tot = time.perf_counter() - t0
    custom_print(f"\nExecution time: {t_tot:.0f} s", style="dim")
    # After solving, invoke plotting for each star
    for label, ok, result in results:
        if not ok or result is None:
            continue

        plot_entries = result["plot_entries"]
        path = result["path"]

        # Skip plotting if no scalarized solutions were found
        if not plot_entries or not path:
            custom_print(
                f"No scalarized solutions for {label} star.",
                color="yellow",
            )
            continue

        vacuum_sols = result["vacuum_sols"]
        nu_val = result["nu_val"]

        plotResults_multi(
            plot_entries,
            xi,
            lmbda,
            m,
            nu_val,
            vacuum_sols,
            path,
            zoom_regions = [
        {
            "x_min": 200,
            "x_max": 201,
            "y_min": 4.33e-5,
            "y_max": 4.4e-5,
            "n_points": 2,
        },
        {
            "x_min": 250,
            "x_max": 251,
            "y_min": -1.028e-4,
            "y_max": -1.018e-4,
            "n_points": 2,
        }
    ],
            star_label=label,
            extra_functions=extra_plot_functions,
        )


if __name__ == "__main__":
    main()
