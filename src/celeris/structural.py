"""Structural factors as of an origin T, used as LightGBM inputs (candidate group "struct").

The demand in this data behaves like  latent = level x season(region, month) x macro(family, t) x EV(class, t),
placed on a calendar-anchored ordering cycle (an order carries the latent months since the previous order).
Everything here is estimated at origin T from months <= T only; the macro and EV values read at the target
month come from the organiser's macro path (macro_indicators.csv runs to 2028-05 as a forecast) and are
declared look-ahead columns (door "macro_path").

  season[r, m]   region x calendar-month factor (mean 1), series-normalised demand, last 36 months
  macro[f, t]    exp(sum_k b_k z_k(t - L_k)): up to 3 (indicator, lag) terms per family chosen by forward
                 selection on as-of history (ridge-shrunk), fitted on log of the family index
  ev[c, t]       exp(beta_c x EV(t)) for EV / ICE SKUs (Universal = 1), fitted the same way
  level[s]       ratio of sums: demand over the product of factors in the last 24 months (latent level)
  acc[s, tau]    latent months carried by the order in the target month: read off the same calendar month
                 one and two years before (0 = off-phase month)
Outputs per row are ratios to the series scale s, so they sit on the model's target scale.
"""
from __future__ import annotations

import contextlib
import warnings

import numpy as np

from .features import MACRO_COLS, MIDX, MONTHS

COVID = (MIDX["2020-03"], MIDX["2021-06"])
RAMP_TAU = 5.0
MEA_TAU = 5.0      # the Middle East & Africa region opened 2022-01 and ramps on its own curve



@contextlib.contextmanager
def _quiet():
    """NaN-aware reductions over months with no live data return NaN by design (filtered by
    isfinite later); np.errstate does not silence numpy's nan-function RuntimeWarnings."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield

def start_month(P):
    """Month a series starts ramping: SKU launch inside the data, else its first observed month if that is
    after the data start (new region / new account); -inf for series already running in 2019-01."""
    first = np.argmax(~np.isnan(P.Y), axis=1).astype(float)
    st = np.where(P.launch >= 1, P.launch, np.where(first > 0, first, -np.inf))
    return st


def ramp(P, rows, months):
    """Launch ramp 1 - exp(-(k+1)/tau), k = months since the series started (1 for mature series)."""
    k = np.asarray(months)[None, :] - start_month(P)[rows][:, None]
    mea = (P.reg[rows] == P.reg_names.index("Middle East & Africa"))[:, None]
    tau = np.where(mea, MEA_TAU, RAMP_TAU)
    with _quiet():
        r = 1 - np.exp(-(k + 1) / tau)
    return np.where(k < 0, np.nan, np.clip(r, 0.05, 1.0))
LAGS = range(1, 5)
MAX_TERMS = 3
RIDGE = 2.0
SKU_LAMBDA = 30.0
SKU_MACRO = True       # shrinkage of a SKU's macro coefficients toward its family's (ridge prior)


def _z(P, T):
    """Indicators standardised on their history up to T (all months, path included, same transform)."""
    M = P.mac
    mu, sd = M[: T + 1].mean(0), M[: T + 1].std(0) + 1e-9
    return (M - mu) / sd


def _norm_panel(P, T, months):
    """Series-normalised demand n[s, t] = d / mean_s over `months` (NaN where not live)."""
    Y = P.Y[:, months]
    with _quiet():
        mu = np.nanmean(Y, axis=1)
    ok = mu > 0
    return Y / np.where(ok, mu, np.nan)[:, None], ok


def monthly_mask(P, T, window=24):
    """Series that ordered in every observed month of the last `window` months (cycle M): their months are
    single latent months, so they show seasonality and macro moves without cycle accumulation."""
    W = P.Y[:, max(0, T - window + 1): T + 1]
    obs = ~np.isnan(W)
    return (obs.sum(1) >= window - 2) & ((np.nan_to_num(W, nan=1) > 0) | ~obs).all(1)


SEASON_WIN = 96
ONEOFF_CAP = 3.0
AM_DAMP = 1.0
SKU_MODE = "own"
LEVEL_WIN = 36
SKU_TERMS = 2


def season(P, T, adj=None):
    """S[region, calendar month 1..12] from monthly orderers over the last SEASON_WIN months <= T (COVID
    months out), optionally after dividing out other log factors adj[series, month] (backfit)."""
    months = np.array([t for t in range(max(0, T - SEASON_WIN + 1), T + 1) if not (COVID[0] <= t <= COVID[1])])
    N, ok = _norm_panel(P, T, months)
    if adj is not None:
        N = N / np.exp(adj[:, months])
    ok = ok & monthly_mask(P, T)
    S = np.ones((len(P.reg_names), 13))
    cal = np.array([int(MONTHS[t][5:]) for t in months])
    for r in range(len(P.reg_names)):
        m = ok & (P.reg == r)
        if m.sum() < 20:
            continue
        for mon in range(1, 13):
            v = N[m][:, cal == mon]
            S[r, mon] = np.nanmean(v) if np.isfinite(v).any() else 1.0
        S[r, 1:] /= np.nanmean(S[r, 1:])
    return S


def _fit_log(y, X, cand_names):
    """Forward selection of up to MAX_TERMS columns of X for y (ridge), on finite rows."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok] - y[ok].mean(), X[ok] - X[ok].mean(0)
    if len(y) < 24:
        return [], np.zeros(0)
    chosen, used_ind = [], set()
    best_sse = (y ** 2).sum()
    for _ in range(MAX_TERMS):
        best = None
        for j, (ind, lag) in enumerate(cand_names):
            if ind in used_ind:
                continue
            A = X[:, chosen + [j]]
            b = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ y)
            sse = ((y - A @ b) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, j, b)
        if best is None or best[0] > best_sse * 0.97:   # needs >= 3% less residual error to add a term
            break
        best_sse = best[0]
        chosen.append(best[1])
        used_ind.add(cand_names[best[1]][0])
    if not chosen:
        return [], np.zeros(0)
    A = X[:, chosen]
    b = np.linalg.solve(A.T @ A + RIDGE * np.eye(len(chosen)), A.T @ y)
    return chosen, b


def factors(P, T):
    """Season, EV class factors and SKU macro multipliers as of T, by two backfit passes: season on raw
    demand -> EV and macro -> season again on EV / macro-adjusted demand -> EV and macro again."""
    key = (T, id(P.Y), id(P.mac))
    cache = P.__dict__.setdefault("_struct_cache", {})
    if key in cache:
        return cache[key]
    S = season(P, T)
    F = _fit_given_season(P, T, S)
    for _ in range(BACKFIT):
        adj = F["macs"][P.static["sku_code"].values] + F["evlog"][P.static["power"].values]
        S = season(P, T, adj)
        F = _fit_given_season(P, T, S)
    F["FS"] = family_season(P, T, F["S"], FAM_SEAS_SHRINK) if FAM_SEAS_SHRINK < 1 else np.ones((len(P.fam_names), 13))
    cache[key] = F
    return F


BACKFIT = 1
FAM_SEAS_SHRINK = 1.0


def family_season(P, T, S, shrink):
    """FS[family, month]: family deviation from the region profile (mean 1), shrunk toward 1."""
    months = np.array([t for t in range(max(0, T - SEASON_WIN + 1), T + 1) if not (COVID[0] <= t <= COVID[1])])
    N, ok = _norm_panel(P, T, months)
    ok = ok & monthly_mask(P, T)
    cal = np.array([int(MONTHS[t][5:]) for t in months])
    Nd = N / S[P.reg][:, cal]
    FS = np.ones((len(P.fam_names), 13))
    for f in range(len(P.fam_names)):
        m = ok & (P.fam == f)
        if m.sum() < 20:
            continue
        for mon in range(1, 13):
            v = Nd[m][:, cal == mon]
            FS[f, mon] = np.nanmean(v) if np.isfinite(v).any() else 1.0
        FS[f, 1:] /= np.nanmean(FS[f, 1:])
        FS[f, 1:] = 1 + (1 - shrink) * (FS[f, 1:] - 1)
    return FS


def _fit_given_season(P, T, S):
    Z = _z(P, T)
    t0 = max(MIDX["2019-07"], T - 59)
    months = np.array([t for t in range(t0, T + 1) if not (COVID[0] <= t <= COVID[1])])
    N, ok = _norm_panel(P, T, months)
    ok = ok & monthly_mask(P, T, 36)
    cal = np.array([int(MONTHS[t][5:]) for t in months])
    Nd = N / S[P.reg][:, cal]                                   # de-seasonalised
    power = P.static["power"].values
    ev_j = MACRO_COLS.index("EV_Adoption_Index")
    NM = P.mac.shape[0]
    # EV class factors, identified against Universal SKUs in the same months (same season and macro, no EV
    # effect): log(index_EV / index_Universal) and log(index_ICE / index_Universal) regressed on the EV index
    evlog = np.zeros((3, NM))
    Na, oka = _norm_panel(P, T, months)                         # all series (cycles average out in 6-month sums)
    Nda = Na / S[P.reg][:, cal]
    m_u = oka & (power == 2)
    idx_u = np.nanmean(Nda[m_u], axis=0) if m_u.sum() >= 10 else None
    for c in (0, 1):                                            # ICE, EV; Universal stays 0
        m = oka & (power == c)
        if m.sum() < 5 or idx_u is None:
            continue
        with _quiet():
            idx = np.nanmean(Nda[m], axis=0)
        k6 = np.ones(6) / 6
        with _quiet():
            y = np.log(np.convolve(idx, k6, mode="same") / np.convolve(idx_u, k6, mode="same"))
        y[:3] = np.nan
        y[-3:] = np.nan
        x = P.mac[months, ev_j]
        g = np.isfinite(y)
        if g.sum() > 24:
            xc = x[g] - x[g].mean()
            beta = float((xc * (y[g] - y[g].mean())).sum() / ((xc ** 2).sum() + 1e-9))
            evlog[c] = beta * (P.mac[:, ev_j] - P.mac[months, ev_j].mean())
    out_beta = {c: (evlog[c][1] - evlog[c][0]) / (P.mac[1, ev_j] - P.mac[0, ev_j] + 1e-9) for c in (0, 1)}
    # macro per family, on the EV-adjusted index
    cand = [(k, L) for k in range(len(MACRO_COLS)) if k != ev_j for L in LAGS]
    macl = np.zeros((len(P.fam_names), NM))
    sku = P.static["sku_code"].values
    macs = np.zeros((sku.max() + 1, NM))
    terms = {}
    for f in range(len(P.fam_names)):
        m = ok & (P.fam == f)
        if m.sum() < 10:
            continue
        Nf = Nd[m] / np.exp(evlog[power[m]][:, months])
        idx = np.nanmean(Nf, axis=0)
        y = np.log(np.convolve(idx, np.ones(3) / 3, mode="same"))
        y[[0, -1]] = np.nan                                     # edge months of the 3-month mean
        X = np.column_stack([Z[np.clip(months - L, 0, None), k] for k, L in cand])
        chosen, b = _fit_log(y, X, cand)
        Zs = np.zeros((NM, len(chosen)))
        for i, (j, bj) in enumerate(zip(chosen, b)):
            k, L = cand[j]
            shifted = np.full(NM, np.nan)
            shifted[L:] = Z[: NM - L, k]
            Zs[:, i] = np.nan_to_num(shifted)
            macl[f] += bj * Zs[:, i]
        # SKU-specific coefficients on the family's terms, shrunk toward the family coefficients
        if chosen:
            A_all = X[:, chosen]
            for k_sku in np.unique(sku[P.fam == f]):
                ms = oka & (sku == k_sku)
                if ms.sum() == 0:
                    macs[k_sku] = Zs @ b
                    continue
                with _quiet():
                    idx_s = np.nanmean(Nda[ms] / np.exp(evlog[power[ms]][:, months]), axis=0)
                    ys = np.log(np.convolve(idx_s, np.ones(3) / 3, mode="same"))
                ys[[0, -1]] = np.nan
                g = np.isfinite(ys) & np.isfinite(A_all).all(1)
                if g.sum() < 24:
                    macs[k_sku] = Zs @ b
                    continue
                yc = ys[g] - ys[g].mean()
                if SKU_MODE == "own":
                    # the SKU picks its own driver(s) among the family's indicators at lags 1..4
                    inds = sorted({cand[j][0] for j in chosen})
                    cols = [i for i, (k, L) in enumerate(cand) if k in inds and 1 <= L <= 4]
                    Ac = X[g][:, cols] - X[g][:, cols].mean(0)
                    path = np.zeros(NM)
                    resid = yc.copy()
                    for _ in range(SKU_TERMS):
                        sse = [((resid - Ac[:, i] * (Ac[:, i] @ resid) / (Ac[:, i] @ Ac[:, i] + SKU_LAMBDA)) ** 2).sum()
                               for i in range(len(cols))]
                        i = int(np.argmin(sse))
                        bi = (Ac[:, i] @ resid) / (Ac[:, i] @ Ac[:, i] + SKU_LAMBDA)
                        resid = resid - Ac[:, i] * bi
                        k, L = cand[cols[i]]
                        sh = np.zeros(NM)
                        sh[L:] = Z[: NM - L, k]
                        path += bi * sh
                    macs[k_sku] = path
                else:
                    A = A_all[g] - A_all[g].mean(0)
                    bs = np.linalg.solve(A.T @ A + SKU_LAMBDA * np.eye(len(b)), A.T @ yc + SKU_LAMBDA * b)
                    macs[k_sku] = Zs @ bs
        terms[P.fam_names[f]] = [(MACRO_COLS[cand[j][0]], cand[j][1], round(float(bj), 3)) for j, bj in zip(chosen, b)]
    for k_sku in np.unique(sku):                                  # SKUs of families without a fit
        if not macs[k_sku].any():
            macs[k_sku] = macl[P.fam[sku == k_sku][0]]
    return dict(S=S, macl=macl, macs=macs, evlog=evlog, terms=terms, ev_beta=out_beta)


def struct_block(P, T, h, rows, s):
    """Structural features for target month tau = T + h (ratios to the scale s)."""
    tau = T + h
    F = factors(P, T)
    n = len(rows)
    fam, reg, power = P.fam[rows], P.reg[rows], P.static["power"].values[rows]
    skc = P.static["sku_code"].values[rows]
    MAC = F["macs"][skc] if SKU_MACRO else F["macl"][fam]
    if AM_DAMP != 1.0:   # Aftermarket demand follows the macro path at reduced amplitude
        am = P.H[rows, T] == P.chan_names.index("Aftermarket")
        MAC = np.where(am[:, None], AM_DAMP * MAC, MAC)
    win = np.arange(max(0, T - LEVEL_WIN + 1), T + 1)
    cal_w = np.array([int(MONTHS[t][5:]) for t in win])
    fac_w = (F["S"][reg][:, cal_w] * F["FS"][fam][:, cal_w] * np.exp(MAC[:, win]) * np.exp(F["evlog"][power][:, win])
             * np.nan_to_num(ramp(P, rows, win), nan=1.0))
    Yw = P.Y[rows][:, win].copy()
    live = ~np.isnan(Yw)
    if ONEOFF_CAP:   # one-off orders (about 5x normal, ~0.3% of order months) would lift the level for 2 years
        with _quiet():
            nzv = np.where(Yw > 0, Yw, np.nan)
            med = np.nanmedian(nzv, axis=1)
        big = Yw > ONEOFF_CAP * med[:, None]
        Yw = np.where(big, med[:, None], Yw)
    with _quiet():
        level = np.nansum(Yw, 1) / np.where(live, fac_w, 0).sum(1)       # latent level per month
    mon = int(MONTHS[tau][5:])
    seas = F["S"][reg, mon]
    mac = np.exp(MAC[:, tau])
    ev = np.exp(F["evlog"][power, tau])
    rmp = np.nan_to_num(ramp(P, rows, [tau])[:, 0], nan=1.0)
    # order accumulation at the target month, from the same calendar month 1 and 2 years back
    acc = np.full(n, np.nan)
    W = P.Y[rows, max(0, T - 23): T + 1]
    annual = (np.nansum(W == 0, 1) == 2) & ((~np.isnan(W)).sum(1) >= 22)   # one shutdown month a year
    t1 = tau - 12 * int(np.ceil(h / 12))                             # latest same calendar month <= T
    for t in (t1, t1 - 12):
        if t < 1:
            continue
        y_t = P.Y[rows, t]
        prev = np.full(n, np.nan)
        for g in range(1, 13):                                       # months since the previous order
            hit = np.isnan(prev) & (np.nan_to_num(P.Y[rows, t - g], nan=0) > 0) if t - g >= 0 else np.zeros(n, bool)
            prev[hit] = g
        a = np.where(np.nan_to_num(y_t, nan=-1) > 0, np.nan_to_num(prev, nan=1), np.where(y_t == 0, 0.0, np.nan))
        a = np.where((a == 2) & annual, 1.5, a)
        acc = np.where(np.isnan(acc), a, acc)
    mac_w = np.exp(MAC[:, win]).mean(1)
    ev_w = np.exp(F["evlog"][power][:, win]).mean(1)

    def lat(t):   # latent factor of month t for every row
        return (F["S"][reg, int(MONTHS[t][5:])] * F["FS"][fam, int(MONTHS[t][5:])] * np.exp(MAC[:, t]) * np.exp(F["evlog"][power, t])
                * np.nan_to_num(ramp(P, rows, [t])[:, 0], nan=1.0))
    # the order carries the latent months since the previous order: sum their own factors
    a = np.where(np.isnan(acc), 1.0, acc)
    carried = lat(tau) * np.minimum(a, 1.0)
    for j in range(1, 12):
        w = np.clip(a - j, 0, 1)                                     # 0.5 for the shutdown month of an A cycle
        if not w.any():
            break
        carried = carried + w * lat(tau - j)
    with _quiet():
        f = {
            "st_pred": level * carried / s,
            "st_flat": level * seas * mac * ev * rmp / s,                  # latent monthly rate, no cycle placement
            "st_mac": mac / mac_w,                                   # macro move vs the level window
            "st_ev": ev / ev_w,
            "st_seas": seas,
            "st_acc": acc,
        }
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in f.items()}
