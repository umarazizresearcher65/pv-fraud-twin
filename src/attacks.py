"""Theft (fraud) generator for PV generation data. Works on capacity-normalised half-hourly curves."""
import numpy as np, pandas as pd
SEED = 42
CF_COLS = []        # set by caller: attacks.CF_COLS = [...]
NB = {}             # set by caller: attacks.NB = {customer: [neighbours]}
CAP = 0.5                                   # max kWh per kWp per half hour (physical limit)
SLOT_H = (np.arange(48) + 1) * 0.5          # slot end time (hours)
TOU = (SLOT_H > 12) & (SLOT_H <= 15)        # peak-tariff window 12:00-15:00

# ---------- attack functions: x = one day (48 values) -> manipulated day ----------
def a_scale(x, p, r):        # A1 / A7: whole day x (1+a)
    return x * (1 + p["a"] * r.uniform(0.9, 1.1))
def a_random(x, p, r):       # A2: every half hour gets its own random boost
    return x * (1 + r.uniform(p["lo"], p["hi"], 48))
def a_const(x, p, r):        # A3: a fixed amount added during daylight
    return x + np.where(x > 0.005, p["c"], 0)
def a_peak(x, p, r):         # A4: boost only +-3 slots around the daily peak (paper 2, type 2)
    y = x.copy(); k = int(np.argmax(x)); w = np.arange(max(0, k - 3), min(48, k + 4))
    y[w] = x[w] * (1 + r.uniform(p["lo"], p["hi"], len(w))); return y
def a_shift(x, p, r):        # A5: move energy into 12:00-15:00, daily total unchanged (paper 2, type 3)
    y = x.copy(); d = int(r.choice([4, 5, 6])); src = np.where((x > 0.005) & ~TOU)[0]
    src = [s for s in src if 0 <= s + d < 48 and TOU[s + d]]
    for s in src:
        e = r.uniform(p["lo"], p["hi"]) * x[s]; y[s] -= e; y[s + d] += e
    return y
ATTACKS = {"A1_scale": a_scale, "A2_random": a_random, "A3_const": a_const, "A4_peak": a_peak,
           "A5_shift": a_shift, "A6_replay": None, "A7_small": a_scale}

def draw_params(kind, r):
    if kind == "A1_scale": return {"a": r.uniform(0.1, 0.5)}
    if kind == "A7_small": return {"a": r.uniform(0.02, 0.08)}
    if kind in ("A2_random", "A4_peak", "A5_shift"): return {"lo": 0.1, "hi": 0.5}
    if kind == "A3_const": return {"c": r.uniform(0.02, 0.06)}
    if kind == "A6_replay": return {}

# ---------- persistent theft scenario (our realistic protocol) ----------
def make_scenario(df, thief_frac=0.10,
                  kinds=("A1_scale", "A2_random", "A3_const", "A4_peak", "A5_shift", "A6_replay", "A7_small"),
                  min_days=30, max_days=150, collusion=0, seed=SEED, eligible=None):
    """Each thief keeps ONE attack type over a continuous period (30-150 days).
       collusion=m -> each thief recruits m of its neighbours, who cheat (A1) over the same period."""
    r = np.random.default_rng(seed)
    df = df.sort_values(["customer", "date"]).reset_index(drop=True)
    X = df[CF_COLS].to_numpy(float); Xr = X.copy()
    y = np.zeros(len(df), np.int8); mask = np.zeros(X.shape, bool)
    kind_col = np.array([""] * len(df), dtype=object)
    custs = np.array(sorted(df.customer.unique()))
    pool = np.array(sorted(eligible)) if eligible is not None else custs
    thieves = r.choice(pool, max(1, int(round(thief_frac * len(pool)))), replace=False)
    rows_by_c = {c: np.where(df.customer.values == c)[0] for c in custs}
    meta, taken = [], set()
    for i, c in enumerate(thieves):
        if c in taken: continue
        kind = kinds[i % len(kinds)]; p = draw_params(kind, r)
        rows = rows_by_c[c]; L = min(int(r.integers(min_days, max_days + 1)), len(rows))
        s0 = int(r.integers(0, len(rows) - L + 1)); att = rows[s0:s0 + L]
        group = [(c, kind, p)]
        if collusion > 0:
            mates = [m for m in NB[int(c)] if m in rows_by_c and m not in taken and m not in thieves][:collusion]
            group += [(m, "A1_scale", draw_params("A1_scale", r)) for m in mates]
        for (cc, kk, pp) in group:
            rr = rows_by_c[cc]
            for j in rr[np.isin(df.date.values[rr], df.date.values[att])]:
                x = X[j]
                if df.fault.values[j] or x.sum() <= 0: continue
                if kk == "A6_replay":                       # copy a sunny day onto a cloudy day
                    gap = np.abs((df.date.values[rr] - df.date.values[j]).astype("timedelta64[D]").astype(int))
                    win = rr[gap <= 10]; best = win[np.argmax(X[win].sum(1))]
                    if x.sum() >= 0.7 * X[best].sum(): continue
                    xn = X[best].copy()
                else:
                    xn = ATTACKS[kk](x, pp, r)
                xn = np.clip(xn, 0, CAP)
                if kk != "A6_replay": xn[x <= 0.0005] = x[x <= 0.0005]   # never create sun where there is none
                ch = np.abs(xn - x) > 1e-6
                if ch.any(): Xr[j] = xn; mask[j] = ch; y[j] = 1; kind_col[j] = kk
            taken.add(cc)
            meta.append({"customer": int(cc), "kind": kk, "leader": int(c), "params": pp,
                         "start": str(df.date.values[att[0]])[:10], "end": str(df.date.values[att[-1]])[:10],
                         "days_changed": int(y[rr].sum())})
    out = df[["customer", "date", "period", "role", "fault", "kwp_eff"]].copy()
    out["y"] = y; out["kind"] = kind_col
    return {"info": out, "X_true": X.astype(np.float32), "X_rep": Xr.astype(np.float32),
            "slot_mask": mask, "meta": pd.DataFrame(meta)}

# ---------- paper-2 protocol: random scattered prosumer-days, 3 types ----------
def make_paper2(df, frac=0.15, seed=SEED):
    r = np.random.default_rng(seed)
    df = df.sort_values(["customer", "date"]).reset_index(drop=True)
    X = df[CF_COLS].to_numpy(float); Xr = X.copy()
    y = np.zeros(len(df), np.int8); mask = np.zeros(X.shape, bool)
    kind_col = np.array([""] * len(df), dtype=object)
    cand = np.where((~df.fault.values) & (X.sum(1) > 0))[0]
    for n, j in enumerate(r.choice(cand, int(frac * len(df)), replace=False)):
        kk = ["A1_scale", "A4_peak", "A5_shift"][n % 3]
        pp = {"a": r.uniform(0.1, 0.5)} if kk == "A1_scale" else {"lo": 0.1, "hi": 0.5}
        xn = np.clip(ATTACKS[kk](X[j], pp, r), 0, CAP); ch = np.abs(xn - X[j]) > 1e-6
        if ch.any(): Xr[j] = xn; mask[j] = ch; y[j] = 1; kind_col[j] = kk
    out = df[["customer", "date", "period", "role", "fault", "kwp_eff"]].copy()
    out["y"] = y; out["kind"] = kind_col
    return {"info": out, "X_true": X.astype(np.float32), "X_rep": Xr.astype(np.float32),
            "slot_mask": mask, "meta": None}