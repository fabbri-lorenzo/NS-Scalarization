"""
Regression test against solutions computed with a separate solver.

This repository works in the Jordan frame. The reference values were computed once
in the Einstein frame, where the V = 0 exterior is known analytically, so they do not
depend on r_max; sigma0, the ADM mass and the charge are the same in both frames. The
two calculations share only the SLy4 fit and the two central densities.

Run from the repository root (a few minutes, two processes):

    python -m Tests.test_reference          # or: pytest Tests/test_reference.py
"""

import contextlib
import io
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp

from Utils.core import solve_model
from Utils.params import M, SM, rho0_heavyS, rho0_lightS
from Utils.EOS import p_SLy4, rho_SLy4
from Utils.analysis import adm_mass_from_sol, integrate_star, running_charge

# (rho0, xi, lambda, mu [eV]) -> {n: (sigma0/M_Pl, ADM/Msun, Q/ADM)}; None = not compared
REFERENCE = {
    # below the threshold xi_c = 2.665 of the light star
    (rho0_lightS, 2.5, 0.0, 0.0): {},
    (rho0_lightS, -0.25, 1e-60, 0.0): {},
    (rho0_lightS, 5.0, 0.0, 0.0): {0: (1.067080e-1, 1.0634, 0.43228)},
    (rho0_heavyS, 10.0, 0.0, 0.0): {0: (8.921354e-2, 2.1588, 0.23040)},
    (rho0_lightS, 100.0, 0.0, 0.0): {
        0: (3.710837e-2, 1.0463, 0.59796),
        1: (1.614998e-2, 1.0783, -0.054546),
        2: (9.176240e-3, 1.1150, 0.014021),
    },
    # three modes within 3% in sigma0
    (rho0_lightS, 100.0, 1e-60, 0.0): {
        0: (8.100319e-8, 1.1361, None),
        1: (8.094606e-8, 1.1361, None),
        2: (7.885888e-8, 1.1361, None),
    },
    (rho0_lightS, 10.0, 0.0, 1e-11): {0: (8.082520e-2, 1.0346, None)},
}

# rho0 -> (M/Msun, R/km) without scalar field
GR_LIMIT = {rho0_lightS: (1.13612, 11.7826), rho0_heavyS: (2.01965, 10.4667)}

TOL_SIGMA0, TOL_MASS, TOL_CHARGE = 1e-3, 1e-3, 3e-3


def _solve(case):
    rho0, xi, lmbda, mu = case
    params = dict(xi=xi, lmbda=lmbda, m=mu, nu=0.0, parallel=False)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # solve_model writes its CSV to ./Results
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = solve_model(params, rho0)
        finally:
            os.chdir(cwd)
    return {
        int(e["label"].split("=")[1]): (
            abs(float(e["sol"].y[2, 0])) / M,
            e["ADM_mass"] / SM,
            e["scalar_charge"] / e["ADM_mass"],
        )
        for e in result["plot_entries"]
    }


def _check(case, found):
    expected = REFERENCE[case]
    assert sorted(found) == sorted(expected), f"{case}: modes {sorted(found)}"
    for n, reference in expected.items():
        for value, ref, tol in zip(
            found[n], reference, (TOL_SIGMA0, TOL_MASS, TOL_CHARGE)
        ):
            if ref is not None:
                assert abs(value / ref - 1.0) < tol, f"{case} n={n}: {value} vs {ref}"


def test_gr_limit():
    for rho0, (mass, radius) in GR_LIMIT.items():
        sol, _, R_star = integrate_star(
            0.0, p_SLy4, rho_SLy4, 1e-2, 3e5, 0.0, 0.0, 0.0, 0.0, rho0, 1e-10
        )
        assert abs(adm_mass_from_sol(sol, 0.0) / SM / mass - 1.0) < 1e-4
        assert abs(R_star / 1e3 / radius - 1.0) < 1e-3


def test_running_charge():
    """Closed form against Q'' - Q' = Q^3 (lambda = 1, M = 0, prime = d/dln r)."""
    # inwards from Q^2 = 0.01, where the series for the rate is good to 1e-4; the
    # growing mode dies out in this direction
    w = 0.01
    at_half = lambda x, y: y[0] ** 2 - 0.5
    at_half.terminal = True
    sol = solve_ivp(
        lambda x, y: [y[1], y[1] + y[0] ** 3],
        (0.0, -100.0),
        [np.sqrt(w), -np.sqrt(w) * (w - 3 * w**2 + 24 * w**3)],
        method="DOP853", rtol=1e-11, atol=1e-14, dense_output=True, events=at_half,
    )
    x = np.linspace(sol.t[-1], 0.0, 200)
    exact = sol.sol(x)[0]
    closed = running_charge(np.exp(x - x[0]), exact[0], 1.0, 1.0)
    assert np.max(np.abs(closed / exact - 1.0)) < 0.016

    # small coupling: the usual logarithm
    r = np.geomspace(1e-2, 1e10, 50)
    log = 2.0 / np.sqrt(1.0 + 2.0 * 1e-8 * 4.0 * np.log(r))
    assert np.max(np.abs(running_charge(r, 2.0, 1.0, 1e-8) / log - 1.0)) < 1e-7


def test_scalarized_solutions():
    with ProcessPoolExecutor(max_workers=2) as ex:
        for case, found in zip(REFERENCE, ex.map(_solve, REFERENCE)):
            _check(case, found)


if __name__ == "__main__":
    test_gr_limit()
    print("GR limit: OK")
    test_running_charge()
    print("Running charge: OK")
    test_scalarized_solutions()
    print("Scalarized solutions: OK")
