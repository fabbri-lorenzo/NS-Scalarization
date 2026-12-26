from scipy.integrate import quad, solve_ivp
import numpy as np
from Utils.TOV import F, dF_dsigma, initial_conditions, make_tov, StoppingConditions
from Utils.params import c, G_N, M, M2
from Utils.graphics_single import custom_print

# ---------- helpers ----------
def count_nodes_sigma(sigma, target, tol=None, hysteresis=3.0):
    # subtract the vacuum baseline
    s = np.asarray(sigma, dtype=float) - float(target)
    # choose a scale‑aware tolerance if the caller didn’t specify one
    A = np.nanmax(np.abs(s)) if s.size else 0.0
    if tol is None:
        tol = 1e-12 if not np.isfinite(A) else max(1e-12, 1e-6 * A)
    # drop NaNs and points close to zero
    m = np.isfinite(s) & (np.abs(s) > tol)
    s = s[m]
    if s.size < 2:
        return 0
    # compress consecutive sign blocks
    sign = np.sign(s)
    keep = np.concatenate(([True], sign[1:] != sign[:-1]))
    s = s[keep]
    sign = sign[keep]
    # apply a hysteresis: only count a flip if the block spans more than hysteresis×tol
    flips, i0 = 0, 0
    for i1 in range(1, sign.size):
        if sign[i1] != sign[i0]:
            block = s[i0 : i1 + 1]
            if np.nanmax(block) - np.nanmin(block) > hysteresis * tol:
                flips += 1
            i0 = i1
    return flips


def node_count_to_2R(sol, R_star_m, target, idx_sigma=2, n_points=2000):
    """Nodes of sigma - target up to 2 R_*, sampled on the dense output."""
    r_end = float(sol.sol.t_max)
    if R_star_m is not None and np.isfinite(R_star_m):
        r_end = min(r_end, 2.0 * R_star_m)
    r = np.linspace(float(sol.sol.t_min), r_end, n_points)
    return count_nodes_sigma(sol.sol(r)[idx_sigma], target)


def einstein_mass(r, Psi, sigma, dsigma, xi):
    """
    Einstein-frame mass function [m] from the Jordan-frame state at r:

        m(r) = (r sqrt(F)/2M) * [1 - (1 + r F'/2F)^2 * exp(-2 Psi)]
    """
    F_val = F(sigma, xi)
    stretch = 1.0 + r * dF_dsigma(sigma, xi) * dsigma / (2.0 * F_val)
    return 0.5 * r * np.sqrt(F_val / M2) * (1.0 - stretch**2 * np.exp(-2.0 * Psi))


def adm_mass_from_sol(sol, xi):
    """
    ADM mass [kg]: Einstein-frame mass function at the last radius.

    The Jordan-frame estimator -r^2 Psi' exp(-2 Psi) used before still misses
    about (1 + 4 xi) Q^2/2r at finite r, because F'' and F'/r source the metric
    outside the star: 23% of the mass for the light star at xi = 100 and
    r = 275 km. In the Einstein frame only Q^2/4r is left (below 0.1%).
    """
    _, Psi, sigma, dsigma = (float(v) for v in sol.y[:, -1])
    return einstein_mass(float(sol.t[-1]), Psi, sigma, dsigma, xi) * (c * c) / G_N


def canonical_field(sigma, xi):
    """
    Einstein-frame field with canonical kinetic term, in the units of sigma:

        varphi = Int_0^sigma sqrt(M^2 (F + 6 xi^2 s^2)) / F ds

    It equals sigma as long as xi*sigma << M. At xi = 100 the light star still
    has xi*sigma/M ~ 0.3 at 300 km, so sigma itself is not yet Q/r there.
    """

    def dvarphi(u):
        f = 1.0 + xi * u * u
        return np.sqrt(f + 6.0 * (xi * u) ** 2) / f

    return M * quad(dvarphi, 0.0, sigma / M, epsabs=0.0, epsrel=1e-10)[0]


def _tail_shape(r, M_len):
    """Massless static solution on Schwarzschild, -ln(1 - 2M/r)/2M = (1 + M/r + ...)/r."""
    return -np.log1p(-2.0 * M_len / r) / (2.0 * M_len)


def _running_rate(w):
    """-dln|Q|/dln r of a quartic tail, with w = lambda Q^2 (see running_charge)."""
    return (np.sqrt(1.0 + 12.0 * w) - 1.0) / 6.0


def running_charge(r, Q, r_bar, lmbda, M_len=0.0):
    """
    Charge Q(r) of a quartic tail varphi = Q(r) h(r), from its value Q at r_bar.

    With x = ln r - 2M/r and prime = d/dx, the static equation outside the star is
    Q'' - Q' = lambda Q^3 to first order in M/r. Its decaying solutions have
    Q' = -Q G(lambda Q^2) with G + G^2 + 2 w G dG/dw = w, that is

        G(w) = w - 3 w^2 + 24 w^3 - ... ~ [sqrt(1 + 12 w) - 1]/6,

    within 6% of the exact rate up to w = 0.5, the largest value at 250 km in the
    scans. This integrates to

        x - x_bar = I(s) - I(s_bar),   s = sqrt(1 + 12 lambda Q^2),
        I(s) = 3/(s - 1) + (3/2) ln[(s + 1)/(s - 1)],

    and for lambda Q^2 << 1 to Q/sqrt(1 + 2 lambda Q^2 (x - x_bar)).
    """
    r = np.asarray(r, dtype=float)
    w_bar = lmbda * Q**2
    s_bar = np.sqrt(1.0 + 12.0 * w_bar)
    # x - x_bar on a grid in d = ln[Q(r)/Q]. In this form I(s) - I(s_bar) keeps its
    # digits when lambda Q^2 is tiny.
    d = np.linspace(8.0, -8.0, 32001)
    s = np.sqrt(1.0 + 12.0 * w_bar * np.exp(2.0 * d))
    x = (
        np.expm1(-2.0 * d) * (s + 1.0) * (s_bar + 1.0) / (4.0 * w_bar * (s + s_bar))
        + 3.0 * np.log((s + 1.0) / (s_bar + 1.0))
        - 3.0 * d
    )
    x_r = np.log(r / r_bar) - 2.0 * M_len * (1.0 / r - 1.0 / r_bar)
    return Q * np.exp(np.interp(x_r, x, d, left=np.nan, right=np.nan))


def tail_residual(r, Psi, sigma, dsigma, xi, m2, lmbda):
    """
    Shooting residual for nu = 0: how far the state at r is from the decaying
    exterior solution of sigma_tail(). Same units as sigma'.

        delta = varphi' - varphi [h'/h - m/sqrt(1 - 2M/r) - G(w)/r]

    with w = lambda (varphi/h)^2 and G the rate at which the charge of a quartic
    tail runs (running_charge). For xi*sigma << M and M/r -> 0 this is
    sigma' + (sigma/r)[1 + m r + G(lambda sigma^2 r^2)]. The stellar mass is read
    from the state itself, so it does not have to be known before shooting.
    """
    f, fp = F(sigma, xi) / M2, dF_dsigma(sigma, xi) * dsigma / M2
    r_E = r * np.sqrt(f)
    dr_E = np.sqrt(f) * (1.0 + r * fp / (2.0 * f))
    dvarphi = dsigma * np.sqrt(f + 6.0 * (xi * sigma / M) ** 2) / f / dr_E
    varphi = canonical_field(sigma, xi)
    M_len = einstein_mass(r, Psi, sigma, dsigma, xi)
    h = _tail_shape(r_E, M_len)
    g_tt = 1.0 - 2.0 * M_len / r_E
    dh = -1.0 / (r_E**2 * g_tt)
    rate = _running_rate(lmbda * (varphi / h) ** 2)
    return dvarphi - varphi * (dh / h - np.sqrt(m2 / g_tt) - rate / r_E)


def sigma_tail(r, Q_kg, M_kg, xi, m2=0.0, lmbda=0.0, r_bar=None):
    """
    Analytic exterior sigma(r) for a given charge, to overlay on the numerics:

        varphi = Q h(r) e^{-m r},

    mapped back from varphi to sigma. Exact outside the star for V = 0. For
    lambda != 0 the charge runs with r: Q is its value at r_bar and Q(r) comes
    from running_charge().
    """
    r = np.asarray(r, dtype=float)
    Q = Q_kg * M * G_N / (c * c)
    M_len = M_kg * G_N / (c * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        if lmbda != 0.0:
            Q = running_charge(r, Q, r_bar, lmbda, M_len)
        varphi = Q * _tail_shape(r, M_len) * np.exp(-np.sqrt(m2) * r)
    s_max = 0.5 * M if xi >= 0.0 else min(0.5, 0.9 / np.sqrt(-xi)) * M  # F > 0
    grid = np.linspace(0.0, s_max, 2001)
    varphi_grid = np.array([canonical_field(g, xi) for g in grid])
    return np.sign(varphi) * np.interp(np.abs(varphi), varphi_grid, grid, right=np.nan)


def tail_charge_yukawa(
    sol, m, nu, *, idx_sigma=2, r_window=("frac", 0.6, 0.95), n_points=400
):
    """
    Compute Q for a Yukawa tail:
        σ(r) ≈ σ_∞ + (Q/r) * e^{-m r},  with  σ_∞ = ±|nu|.
    Robustly estimate Q over a tail window using:
        Q(r) = r * e^{m r} * (σ(r) - σ_∞),
    then return the median over the window.

    Notes:
    - Using σ (not σ′) avoids the asymptotic (1 + m r) blow-up in σ′.
    - σ_∞ sign is chosen by matching the tail to +|nu| or -|nu|.
    """
    import numpy as np

    # choose window (fractional or absolute) and sample, using dense_output when available
    r_all = np.asarray(sol.t, dtype=float)
    if isinstance(r_window, tuple) and len(r_window) == 3 and r_window[0] == "frac":
        _, f1, f2 = r_window
        r1 = r_all.min() + f1 * (r_all.max() - r_all.min())
        r2 = r_all.min() + f2 * (r_all.max() - r_all.min())
    else:
        r1, r2 = r_window
    if r2 <= r1:
        r2 = max(r1 * (1.0 + 1e-6), r1 + 1e-6)

    # sample tail
    if hasattr(sol, "sol") and callable(sol.sol):
        r_tail = np.linspace(r1, r2, int(max(50, n_points)))
        y_tail = sol.sol(r_tail)  # (n_state, n_points)
        sigma_tail = np.asarray(y_tail[idx_sigma], dtype=float)
    else:
        mask = (r_all >= r1) & (r_all <= r2)
        r_tail = r_all[mask]
        sigma_tail = np.asarray(sol.y[idx_sigma], dtype=float)[mask]
        if r_tail.size < 10:  # fallback: last 20% of domain
            mask = r_all >= (r_all.min() + 0.8 * (r_all.max() - r_all.min()))
            r_tail = r_all[mask]
            sigma_tail = np.asarray(sol.y[idx_sigma], dtype=float)[mask]

    finite = np.isfinite(sigma_tail)
    r_tail = r_tail[finite]
    sigma_tail = sigma_tail[finite]
    if r_tail.size < 10:
        raise RuntimeError("tail_charge_yukawa: insufficient tail points")

    # pick σ_∞ = ±|nu| by best match to the tail
    nu_abs = float(abs(nu))
    s_plus = nu_abs
    s_minus = -nu_abs
    # choose the sign minimizing the L2 mismatch in the window
    if np.mean((sigma_tail - s_plus) ** 2) <= np.mean((sigma_tail - s_minus) ** 2):
        sigma_inf = s_plus
    else:
        sigma_inf = s_minus

    # Q(r) samples: r * e^{m r} * (σ - σ_inf)
    Q_samples = r_tail * np.exp(m * r_tail) * (sigma_tail - sigma_inf)

    # be robust to small subleading 1/r corrections: median is stable
    return float(np.median(Q_samples))


def scal_charge_from_sol(
    sol,
    xi,
    m2,
    lmbda,
    nu,
    M_kg,
    r_ref,
    *,
    idx_sigma=2,
    r_window_Q=("frac", 0.6, 0.95),
):
    """
    Scalar charge Q [kg], normalised by sigma/M_Pl -> (G Q/c^2) e^{-m r}/r.

    With this normalisation |Q/M_ADM| = sqrt(2) |alpha_A|, where alpha_A is the
    coupling bounded by pulsar timing. If sigma is measured in G = 1 units
    instead, |Q/M_ADM| = |alpha_A|/sqrt(4 pi), a factor sqrt(8 pi) smaller.

    ν == 0:  Q = varphi(r_ref) e^{m r_ref} / h(r_ref), with varphi the canonical
             field and h(r) = (1 + M/r + ...)/r.
               V = 0   : the same number at any r_ref outside the star.
               μ != 0  : the Yukawa factor is divided out.
               λ != 0  : Q runs with r (running_charge), so r_ref is part of the
                         definition. The pair (Q, r_bar) is one parameter, not
                         two: a fit of both just returns its starting guess.
    ν != 0:  Yukawa tail around the vacuum, median over a window.

    Returns (Q, r_bar); r_bar is r_ref when λ != 0 and None otherwise.
    """
    if nu != 0.0:
        # vacuum at sigma_inf^2 = nu^2 - m2/lambda, where V'' = 2 lambda sigma_inf^2
        sigma_inf = np.sqrt(max(0.0, nu**2 - m2 / lmbda)) if lmbda > 0.0 else 0.0
        m = float(np.sqrt(2.0 * lmbda) * sigma_inf)
        Q_num = tail_charge_yukawa(
            sol, m, sigma_inf, idx_sigma=idx_sigma, r_window=r_window_Q
        )
        return Q_num / M * (c * c) / G_N, None

    sigma = float(sol.sol(r_ref)[idx_sigma])
    r_E = r_ref * np.sqrt(F(sigma, xi) / M2)
    Q_num = canonical_field(sigma, xi) / _tail_shape(r_E, M_kg * G_N / (c * c))
    Q_num *= np.exp(np.sqrt(m2) * r_ref)
    return Q_num / M * (c * c) / G_N, (r_ref if lmbda != 0.0 else None)


# Integrator wrapper (returns OdeResult, μ² log, and R_* in meters)
def integrate_star(
    sigma0,
    p_eqState,
    rho_eqState,
    r0,
    r_max,
    xi,
    m2,
    lmbda,
    nu,
    rho0,
    frac_pc,
    method="DOP853",
    stop_at_2r=True,
    record_mu2=False,
    n_int_points=1000,
    stop_runaway=False,
):
    """Integrate one candidate σ₀ from r0 to r_max; optionally stop at 2R and log μ².

    ``stop_runaway`` ends the integration as soon as |σ| grows where it can no
    longer turn back (ν = 0).
    """
    r_span = (r0, r_max)

    y0 = initial_conditions(r0, sigma0, p_eqState, xi, m2, rho0, lmbda, nu)

    # If the center expansion is invalid (NaNs), return a minimal stub result.
    if not np.all(np.isfinite(y0)):

        class _Stub:
            pass

        sol = _Stub()
        sol.t = np.array([r0], dtype=float)
        sol.y = np.array(y0, dtype=float).reshape(4, 1)
        R_star_m = None
        mu2_log = []
        return sol, mu2_log, R_star_m

    p_c = y0[0]

    mu2_log = []
    if record_mu2:
        tov = make_tov(
            p_c, frac_pc, rho_eqState, xi, m2, lmbda, nu, mu2_recorder=mu2_log.append
        )
    else:
        tov = make_tov(p_c, frac_pc, rho_eqState, xi, m2, lmbda, nu)

    events = StoppingConditions(p_c, frac_pc)
    ev_surface = events.pressure_limit()
    ev_blow = events.blowup_guard()

    if stop_at_2r:
        ev_2R = events.double_radius()

        sol = solve_ivp(
            tov,
            r_span,
            y0,
            dense_output=True,
            method=method,
            rtol=1e-8,
            atol=1e-10,
            events=[ev_surface, ev_2R, ev_blow],
        )
    else:
        if n_int_points is not None:
            t_eval = np.logspace(np.log10(r0), np.log10(r_max), n_int_points)
            t_eval[0] = r0
            t_eval[-1] = r_max
        else:
            t_eval = None

        # sigma0 can be as small as 1e-16 M at large lambda: scale its tolerance
        atol = [1e-8, 1e-10, 1e-11 * abs(sigma0) + 1e-300, 1e-15 * abs(sigma0) + 1e-300]
        sol = solve_ivp(
            tov,
            r_span,
            y0,
            t_eval=t_eval,
            dense_output=True,
            method=method,
            rtol=1e-8,
            atol=atol,
            events=(
                [ev_blow, events.runaway(xi, lmbda, rho0 * c * c)]
                if stop_runaway
                else [ev_blow]
            ),
        )

    R_star_m = events.R_star  # set after solve
    return sol, mu2_log, R_star_m
