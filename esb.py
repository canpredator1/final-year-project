#!/usr/bin/env python3
# Save ONLY the rows where AR(1) next-bar estimate is NOT in [Low, High].
# Uses 2-decimal rounding BEFORE the inclusion check.

import os
import math
import numpy as np
import pandas as pd

# ====== SETTINGS ======
CSV_FILE   = "NAK_1d_1y.csv"   # input CSV
DATE_COL   = "Time"
LOW_COL    = "Low"
HIGH_COL   = "High"
CLOSE_COL  = "Close"           # for AR(1) estimate

STEP_UNIT  = "day"             # "day" or "minute"
STEP_N     = 1
MODE       = "fixed"           # "fixed" or "estimate"
MU_FIXED, PHI_FIXED = 0.0, 0.20

DECIMALS   = 2                 # rounding for comparison/output
WINDOW_DAYS= 252 * 2
WINDOW_MINS= 390 * 8
OUT_FILE   = "est_outside_low_high.csv"  # only false rows
# ======================

def _auto_params(step_unit: str, step_n: int):
    su = step_unit.lower().strip()
    if su == "minute":
        min_points   = max(60, 10 * step_n)
        window       = WINDOW_MINS
        gap_tol_mult = 1.2
        step_td      = pd.Timedelta(minutes=step_n)
    else:
        min_points   = 30
        window       = WINDOW_DAYS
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
    return mu, phi

def ar1_next_price_estimate(close_hist: pd.Series, mode: str):
    r = compute_log_returns(close_hist)
    if len(r) < 3:
        return None
    last_price  = float(close_hist.iloc[-1])
    last_return = float(r.iloc[-1])
    if mode == "fixed":
        mu, phi = MU_FIXED, PHI_FIXED
    else:
        mu, phi = fit_ar1_ols(r)
    r_next = mu + phi * last_return
    p_est  = last_price * math.exp(r_next)
    return p_est

def main():
    if not os.path.exists(CSV_FILE):
        raise SystemExit(f"File '{CSV_FILE}' not found.")

    MIN_POINTS, WINDOW, GAP_TOL_MULT, step_td = _auto_params(STEP_UNIT, STEP_N)

    # Load
    df = pd.read_csv(CSV_FILE)
    for c in (DATE_COL, LOW_COL, HIGH_COL, CLOSE_COL):
        if c not in df.columns:
            raise SystemExit(f"CSV must contain '{c}' column.")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

    low_s   = df[LOW_COL].astype(float)
    high_s  = df[HIGH_COL].astype(float)
    close_s = df[CLOSE_COL].astype(float)
    dates   = df[DATE_COL]
    n = len(df)
    if n < MIN_POINTS + 1:
        raise SystemExit(f"Need at least {MIN_POINTS+1} rows; found {n}.")

    gap_tol = step_td * GAP_TOL_MULT

    # Collect ONLY outside cases
    rows = []
    for t in range(MIN_POINTS - 1, n - 1):
        if (dates.iloc[t + 1] - dates.iloc[t]) > gap_tol:
            continue

        lo_hist = max(0, t + 1 - WINDOW)
        hist_close = close_s.iloc[lo_hist:t + 1]

        p_est = ar1_next_price_estimate(hist_close, MODE)
        if p_est is None or not np.isfinite(p_est):
            continue

        # Next bar range
        lo1 = float(low_s.iloc[t + 1])
        hi1 = float(high_s.iloc[t + 1])

        # Round BEFORE checking inclusion
        p_est_r = round(p_est, DECIMALS)
        lo1_r   = round(lo1,  DECIMALS)
        hi1_r   = round(hi1,  DECIMALS)

        lo_b = min(lo1_r, hi1_r)
        hi_b = max(lo1_r, hi1_r)

        # Keep only FALSE cases (outside the range)
        if not (lo_b <= p_est_r <= hi_b):
            side = "below_low" if p_est_r < lo_b else "above_high"
            rows.append({
                "date_t":   dates.iloc[t],        # when estimate was made
                "date_tp1": dates.iloc[t + 1],    # next bar checked
                "p_est":    p_est_r,
                "low_tp1":  lo_b,
                "high_tp1": hi_b,
                "where":    side,                 # which side it missed on
            })

    out = pd.DataFrame(rows, columns=["date_t","date_tp1","p_est","low_tp1","high_tp1","where"])
    out.to_csv(OUT_FILE, index=False)

    print(f"✅ Saved ONLY outside cases to: {OUT_FILE} (rows: {len(out)})")
    if not out.empty:
        print(out.tail(10).to_string(index=False))

if __name__ == "__main__":
    main()
