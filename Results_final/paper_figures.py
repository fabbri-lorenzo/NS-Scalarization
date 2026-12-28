"""
Draw the figures of the paper.

    python Results_final/paper_figures.py

Figs. 1, 2 and 6 use the tables in EMG/scan and ULA/scan, next to this script. The others
solve the stars again, which takes about two minutes. The figures are written next to this
script, with the names they have in the paper.

Fig. 5 follows the quartic tail out to 1e9 km. For this solution the solver stops at
300 km, because an error grows like r when integrating outwards. Beyond 250 km the tail
is therefore found by solving the same equation from 1e14 km inwards, with the charge at
250 km fixed.
"""

import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FixedLocator, LogLocator, MultipleLocator, NullFormatter
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import sz_single
import Utils.graphics_single as graphics_single
from Tests.GR_SLY4 import plot_mass_vs_central_density
from Utils.analysis import running_charge
from Utils.core import run_solve_model_captured
from Utils.graphics_compare import plotResults_compare
from Utils.graphics_scan import plot_scan_results
from Utils.params import G_N, M as M_PL, c, lmbda_to_SI, rho0_lightS

EMG, ULA = OUT / "EMG/scan", OUT / "ULA/scan"
plt.rcParams["font.family"] = "DejaVu Sans"  # matplotlib's default, whatever the local settings


def solve(case):
    """Light star at xi = 100. The solver writes ./Results, so it runs in a scratch folder."""
    lmbda, mu = case
    os.chdir(tempfile.mkdtemp())
    return run_solve_model_captured({"xi": 100, "lmbda": lmbda, "m": mu}, rho0_lightS)[3]


def scan_figures():
    # Fig. 1
    plot_scan_results(
        scan="xi_scan_lambda", lmbda=(0.0, 1e-105, 1e-70, 1e-60), mu=0.0, nu=0.0,
        base_dir=str(EMG), include_modes=tuple(range(10)), EMG_region=True,
        x_range=(0, 10), bound_label_x=0.27, headroom_decades_top=1,
        legend_kw=dict(loc=(0.29, 0.235), ncol=2),
        dpi=600, out_path=str(OUT / "EMG/QM_vs_xi_EMG.png"),
    )
    # Fig. 2
    plot_scan_results(
        scan="lambda_scan", xi=100, mu=0.0, nu=0.0,
        base_dir=str(EMG), include_modes=(0, 1, 2, 3, 4),
        x_range=(0.0, 1.1e-56), bound_label_x=0.72,
        headroom_decades_top=2, headroom_decades_bottom=0,
        dpi=600, out_path=str(OUT / "EMG/QM_vs_lambda_xi100.png"),
    )
    # Fig. 6
    zoom = dict(x_min=8, x_max=9, y_min=0.2, y_max=0.23, n_points=5, only_star="H")
    plot_scan_results(
        scan="xi_scan_mu", lmbda=0.0, mu=(0, 1e-20, 1e-12), nu=0.0,
        base_dir=str(ULA), include_modes=tuple(range(10)),
        x_range=(0, 10), bound_label_x=0.27, headroom_decades_top=1,
        plot_zooms=True, manual_zoom_regions=[zoom], zoom_loc=(0.52, 0.36, 0.62, 0.36),
        dpi=600, out_path=str(OUT / "ULA/QM_vs_xi_ULA.pdf"),
    )
    plt.close("all")


def profile_figures():
    with ProcessPoolExecutor(2) as pool:
        cases = [(0.0, 0.0), (1e-60, 0.0), (0.0, 1e-20), (0.0, 1e-12)]
        free, quartic, massive_20, massive_12 = pool.map(solve, cases)
    vacuum = free["vacuum_sols"]

    # Figs. 3 and 7
    def compare(by_param, param, sigma_scale, title, legend, name):
        folder = tempfile.mkdtemp()
        plotResults_compare(
            entries_by_param={value: res["plot_entries"] for value, res in by_param.items()},
            xi=100, m=0.0, nu=0.0, vacuum_sols=vacuum, savepath=folder,
            star_label="Light", param=param, title=title,
            y_scales={"pressure": "linear", "mu2": "linear", "sigma": sigma_scale},
            sigma_legend_kw=legend,
        )
        plt.close("all")
        shutil.copy(f"{folder}/sigma_compare_param.pdf", OUT / name)

    compare(
        {0.0: free, 1e-60: quartic}, "lambda", "symlog",
        r"$\xi=100$, $\mu=0\,$eV, $v=0\,$eV",
        dict(loc=(0.42, 0.61), bbox_to_anchor=None, ncol=2),
        "EMG/sigma_compare_param.pdf",
    )
    compare(
        {0.0: free, 1e-20: massive_20, 1e-12: massive_12}, "mu", "linear",
        r"$\xi=100$, $\lambda=0$, $v=0\,$eV", None,
        "ULA/sigma_compare_param.pdf",
    )

    # Fig. 8
    folder = tempfile.mkdtemp()
    graphics_single.plotResults_multi(
        massive_12["plot_entries"], 100, 0.0, 1e-12, 0.0, vacuum, folder,
        zoom_regions=[
            dict(x_min=200, x_max=201, y_min=4.33e-5, y_max=4.4e-5, n_points=2),
            dict(x_min=250, x_max=251, y_min=-1.028e-4, y_max=-1.018e-4, n_points=2),
        ],
        star_label="Light",
        extra_functions=[
            dict(
                plot="sigma", function=sz_single.sigma_over_M_coulomb_tail2,
                per_entry=True, label=r"Q/r", color="tab:blue",
            ),
            dict(
                plot="sigma", function=sz_single.sigma_over_M_mass_tail,
                per_entry=True, label=r"\frac{Q}{r} e^{-\mu r}", color="tab:red",
            ),
        ],
    )
    plt.close("all")
    shutil.copy(f"{folder}/sigma.png", OUT / "ULA/sigma_tail_massive.png")

    # Fig. 4: colour and first radius are constants in graphics_single
    coulomb = dict(
        plot="sigma", function=sz_single.sigma_over_M_coulomb,
        per_entry=True, label=r"Q/r", color="tab:blue",
    )
    axis = graphics_single._format_full_radius_axis
    graphics_single.single_curve_color = "#78b41f"
    graphics_single._format_full_radius_axis = lambda e, xmin=0.0: axis(e, xmin=0.0)
    folder = tempfile.mkdtemp()
    graphics_single.plotResults_multi(
        free["plot_entries"], 100, 0.0, 0.0, 0.0, vacuum, folder,
        zoom_regions=[], star_label="Light", extra_functions=[coulomb],
    )
    plt.close("all")
    shutil.copy(f"{folder}/sigma.png", OUT / "EMG/sigma_xi100.png")

    # Fig. 5
    tail_figure(next(e for e in quartic["plot_entries"] if e["label"] == "n=0"), 1e-60)


def tail_from_infinity(m, lam, r_bar, q_bar):
    """
    Charge Q(r) = sigma/h of the solution of

        (1/r^2) d/dr [r^2 (1 - 2M/r) dsigma/dr] = lambda sigma^3

    that decays at infinity and has Q(r_bar) = q_bar. Lengths in km, sigma in M_Pl.
    """
    x_start, x_bar = np.log(1e14), np.log(r_bar)

    def rhs(x, y):  # y = sigma/h, -r^2 (1 - 2M/r) sigma'
        r = np.exp(x)
        h = -np.log1p(-2.0 * m / r) / (2.0 * m)
        return [(y[0] - y[1]) / (h * r * (1.0 - 2.0 * m / r)), -lam * r**3 * (y[0] * h) ** 3]

    def integrate(log_q):
        q = np.exp(log_q)
        w = lam * q**2
        start = [q, q * (1.0 + w - 3 * w**2 + 24 * w**3 - 285 * w**4)]
        return solve_ivp(rhs, (x_start, x_bar), start, method="DOP853", rtol=1e-12, atol=1e-22, dense_output=True)

    guess = -0.5 * np.log(2.0 * lam * (x_start - x_bar))
    miss = lambda log_q: integrate(log_q).y[0, -1] / q_bar - 1.0
    best = integrate(brentq(miss, guess - 0.7, guess + 0.5, xtol=1e-13))
    return lambda r: best.sol(np.log(r))[0]


def tail_figure(entry, lmbda, r_bar=250.0):
    """Charge Q along the quartic tail, in units of the mass of the star."""
    lam = lmbda_to_SI(lmbda) * M_PL**2 * 1e6  # km^-2, for sigma in units of M_Pl
    m = entry["ADM_mass"] * G_N / c**2 / 1e3
    q_bar = entry["scalar_charge"] * G_N / c**2 / 1e3
    near, far = np.geomspace(150.0, r_bar, 60), np.geomspace(r_bar, 1e9, 900)
    r = np.r_[near, far[1:]]
    h = lambda r: -np.log1p(-2.0 * m / r) / (2.0 * m)  # sigma = Q h, with h = (1 + M/r + ...)/r
    numerical = np.r_[
        entry["sol"].sol(near * 1e3)[2] / M_PL / h(near),
        tail_from_infinity(m, lam, r_bar, q_bar)(far[1:]),
    ]
    running = running_charge(r, q_bar, r_bar, lam, m)
    difference = 100 * (running / numerical - 1)
    print(f"Fig. 5: running law / numerical - 1 = {difference.min():+.2f}% to {difference.max():+.2f}%")

    style = {"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(4.7, 3.7), layout="constrained")
        unit = 1e8 / m
        ax.plot(r, numerical * unit, color="#008035", lw=4.0, solid_capstyle="butt", zorder=2, label="Numerical")
        ax.plot(r, running * unit, color="black", lw=1.5, ls=(0, (4, 2.5)), zorder=3, label=r"Running $Q$")
        ax.plot(
            r, q_bar * unit * np.ones_like(r), color="tab:blue", lw=1.6, ls="-.", zorder=1, label=r"Constant $Q$"
        )
        ax.plot([r_bar], [q_bar * unit], "o", color="black", ms=5, zorder=4)
        ax.annotate(rf"$\bar r={r_bar:g}\,$km", (r_bar, q_bar * unit), xytext=(9, 7), textcoords="offset points")
        ax.set(xscale="log", xlim=(100, 1.6e9), ylim=(0, 3.2), xlabel="r [km]")
        ax.set_ylabel(r"$Q/\mathcal{M}$  [$10^{-8}$]")
        ax.xaxis.set_major_locator(FixedLocator([10.0**k for k in range(2, 10)]))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=20))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax.tick_params(axis="x", pad=6)
        ax.set_title(r"$\xi=100$, $\lambda=10^{-60}$, $\mu=0\,$eV, $v=0\,$eV", fontsize=10)
        ax.legend(
            loc="lower left", bbox_to_anchor=(0.02, 0.02), handlelength=2.6, labelspacing=0.45,
            borderpad=0.5, title=r"Light star, $n=0$",
        )
        fig.savefig(OUT / "EMG/sigma_tail_large_r.png", dpi=400, bbox_inches="tight")
        plt.close(fig)


def mass_figure():
    # Fig. 9
    path = plot_mass_vs_central_density(savepath=tempfile.mkdtemp())[2]
    shutil.copy(path, OUT / "mass_vs_rho0.png")


if __name__ == "__main__":
    scan_figures()
    profile_figures()
    mass_figure()
