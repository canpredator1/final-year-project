#!/usr/bin/env python3
# Check if next bar's Close is inside the AR(1) estimate band [P_low, P_high],
# using 2-decimal rounding BEFORE the inclusion check.

import os
import math
import numpy as np
import pandas as pd

# ====== SETTINGS ======
CSV_FILE   = "NAK_1d_1y.csv"   # input CSV
DATE_COL   = "Time"
CLOSE_COL  = "Close"

STEP_UNIT  = "day"             # "day" or "minute"
STEP_N     = 1
MODE       = "fixed"           # "fixed" or "estimate"
MU_FIXED, PHI_FIXED = 0.0, 0.20

BAND_SIGMA = 1.0
DECIMALS   = 2                 # <-- round to 2 decimals for comparison and output
OUT_FILE   = "band_hit_report.csv"
# ======================

def _auto_params(step_unit: str, step_n: int):
    su = step_unit.lower().strip()
    if su == "minute":
        min_points   = max(60, 10 * step_n)
        window       = 390 * 8
        gap_tol_mult = 1.2
        step_td      = pd.Timedelta(minutes=step_n)
    else:
        min_points   = 30
        window       = 252 * 2
        gap_tol_mult = 1.8
        step_td      = pd.Timedelta(days=step_n)
    return int(min_points), int(window), float(gap_tol_mult), step_td

def compute_log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()

def fit_ar1_ols(r: pd.Series):
    r_lag = r.shift(1).dropna()
    y = r.loc[r_lag.index].values
    X = np.column_stack([np.ones(len(r_lag)), r_lag.values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    mu, phi = float(beta[0]), float(beta[1])
    eps = y - (mu + phi * r_lag.values)
    return mu, phi, pd.Series(eps, index=r_lag.index)

def ar1_estimate_and_sigma(close_hist: pd.Series, mode: str):
    r = compute_log_returns(close_hist)
    if len(r) < 3:
        return None, None
    last_price  = float(close_hist.iloc[-1])
    last_return = float(r.iloc[-1])
    if mode == "fixed":
        mu, phi = MU_FIXED, PHI_FIXED
        eps = r.iloc[1:] - (MU_FIXED + PHI_FIXED * r.shift(1).iloc[1:])
        sigma = float(np.nanstd(eps.values, ddof=0))
    else:
        mu, phi, eps_series = fit_ar1_ols(r)
        sigma = float(np.nanstd(eps_series.values, ddof=0))
    r_next = mu + phi * last_return
    p_est  = last_price * math.exp(r_next)
    return p_est, sigma

def main():
    if not os.path.exists(CSV_FILE):
        raise SystemExit(f"File '{CSV_FILE}' not found.")

    MIN_POINTS, WINDOW, GAP_TOL_MULT, step_td = _auto_params(STEP_UNIT, STEP_N)

    df = pd.read_csv(CSV_FILE)
    if DATE_COL not in df.columns or CLOSE_COL not in df.columns:
        raise SystemExit(f"CSV must contain '{DATE_COL}' and '{CLOSE_COL}'.")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

    close_s = df[CLOSE_COL].astype(float)
    dates   = df[DATE_COL]
    if len(df) < MIN_POINTS + 1:
        raise SystemExit(f"Need at least {MIN_POINTS+1} rows; found {len(df)}.")

    gap_tol = step_td * GAP_TOL_MULT

    rows = []
    for t in range(MIN_POINTS - 1, len(df) - 1):
        if (dates.iloc[t + 1] - dates.iloc[t]) > gap_tol:
            continue

        lo = max(0, t + 1 - WINDOW)
        hist = close_s.iloc[lo:t + 1]

        p_est, sigma = ar1_estimate_and_sigma(hist, MODE)
        if p_est is None or sigma is None or not np.isfinite(sigma):
            continue

        close_t = float(hist.iloc[-1])            # Close[t]
        r_next  = math.log(max(p_est, 1e-12) / max(close_t, 1e-12))
        p_low   = close_t * math.exp(r_next - BAND_SIGMA * sigma)
        p_high  = close_t * math.exp(r_next + BAND_SIGMA * sigma)
        close_tp1 = float(close_s.iloc[t + 1])

        # ---- Round BEFORE checking inclusion ----
        p_low_r     = round(p_low, DECIMALS)
        p_high_r    = round(p_high, DECIMALS)
        close_tp1_r = round(close_tp1, DECIMALS)

        # Ensure ordered bounds after rounding
        lo_b = min(p_low_r, p_high_r)
        hi_b = max(p_low_r, p_high_r)

        in_range = (lo_b <= close_tp1_r <= hi_b)

        rows.append({
            "date_t":     dates.iloc[t],
            "date_tp1":   dates.iloc[t + 1],
            "close_t":    round(close_t, DECIMALS),
            "p_low":      lo_b,
            "p_high":     hi_b,
            "close_tp1":  close_tp1_r,
            "in_range":   bool(in_range),
        })

    report = pd.DataFrame(rows, columns=["date_t","date_tp1","close_t","p_low","p_high","close_tp1","in_range"])
    report.to_csv(OUT_FILE, index=False)

    total = len(report)
    true_count = int(report["in_range"].sum()) if total else 0
    false_count = total - true_count
    pct = (true_count / total * 100.0) if total else 0.0

    print(f"✅ Saved report to: {OUT_FILE} (rows: {total})")
    print(f"In-range (True): {true_count} | Out-of-range (False): {false_count} | Hit rate: {pct:.2f}%")
    if total:
        print(report.tail(10).to_string(index=False))

if __name__ == "__main__":
    main()
