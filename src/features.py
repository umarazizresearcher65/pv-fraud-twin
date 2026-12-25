"""Feature builder for the honest twin (same as Block 7), reusable for new theft scenarios.
   Usage: import features as FE; FE.init(OUT_DIR); X, Ytrue, Yrep = FE.build(info, X_rep, X_true, agg="median")"""
import os, json, pickle, warnings, numpy as np, pandas as pd
S = {}
CHANNELS = ["nb_med", "nb_iqr", "ghi", "dni", "dhi", "temp", "cloud", "ghi_cs", "cosz",
            "own_month", "own_ratio", "slot_sin", "slot_cos", "doy_sin", "doy_cos"]

def _nanquant_sorted(a, qs):
    s = np.sort(a, axis=1); n = np.sum(~np.isnan(a), axis=1); out = []
    for q in qs:
        pos = q * np.maximum(n - 1, 0); lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0)); w = pos - lo
        v = (np.take_along_axis(s, lo[:, None], 1)[:, 0] * (1 - w) + np.take_along_axis(s, hi[:, None], 1)[:, 0] * w)
        v[n == 0] = np.nan; out.append(v)
    return out

def nb_stats(cube, agg="median", chunk=40):
    med = np.empty_like(cube); iqr = np.empty_like(cube); NB_IDX = S["NB_IDX"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in range(0, len(S["CUST"]), chunk):
            nb = cube[NB_IDX[a:a + chunk]]
            q25, q50, q75 = _nanquant_sorted(nb, [0.25, 0.5, 0.75])
            med[a:a + chunk] = q50 if agg == "median" else np.nanmean(nb, axis=1)
            iqr[a:a + chunk] = q75 - q25
    return med, iqr

def init(OUT_DIR):
    data = pd.read_pickle(os.path.join(OUT_DIR, "ausgrid_clean.pkl"))
    SN = json.load(open(os.path.join(OUT_DIR, "split_neighbours.json")))
    NB = {int(k): v for k, v in SN["neighbours"].items()}
    WX = pickle.load(open(os.path.join(OUT_DIR, "weather_halfhour.pkl"), "rb"))
    CELL = {int(k): v for k, v in json.load(open(os.path.join(OUT_DIR, "weather_map.json")))["cust_cell"].items()}
    CF_COLS = [c for c in data.columns if c.startswith("CF_")]
    DATES = pd.date_range("2010-07-01", "2013-06-30", freq="D"); D = len(DATES)
    CUST = np.array(sorted(data.customer.unique())); CI = {c: i for i, c in enumerate(CUST)}
    di = ((data.date - DATES[0]).dt.days).to_numpy(); ci = data.customer.map(CI).to_numpy()
    honest = np.full((len(CUST), D, 48), np.nan, np.float32)
    honest[ci, di] = data[CF_COLS].to_numpy(np.float32)
    honest[ci[data.fault.values], di[data.fault.values]] = np.nan
    S.update(dict(data=data, SN=SN, NB=NB, CELL=CELL, CF_COLS=CF_COLS, DATES=DATES, D=D, CUST=CUST, CI=CI, honest=honest,
                  NB_IDX=np.array([[CI[n] for n in NB[int(c)]] for c in CUST])))
    tr_days = DATES < pd.Timestamp("2011-07-01"); month = DATES.month.values
    med_h, _ = nb_stats(honest)
    own_month = np.zeros((len(CUST), 12, 48), np.float32); own_ratio = np.ones((len(CUST), 48), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in CUST:
            k = CI[c]; h = honest[k, tr_days]; m = med_h[k, tr_days]
            for mo in range(1, 13):
                own_month[k, mo - 1] = np.nan_to_num(np.nanmedian(h[month[tr_days] == mo], axis=0))
            ok = m > 0.02; rat = np.where(ok, h / np.where(ok, m, 1), np.nan)
            own_ratio[k] = np.clip(np.nan_to_num(np.nanmedian(rat, axis=0), nan=1.0), 0.3, 3.0)
    slot = np.arange(48); doy = DATES.dayofyear.values
    TIME = np.stack([np.broadcast_to(np.sin(2*np.pi*slot/48), (D, 48)), np.broadcast_to(np.cos(2*np.pi*slot/48), (D, 48)),
                     np.broadcast_to(np.sin(2*np.pi*doy/365.25)[:, None], (D, 48)),
                     np.broadcast_to(np.cos(2*np.pi*doy/365.25)[:, None], (D, 48))], -1).astype(np.float32)
    WXN = {c: np.stack([w["ghi"]/1000, w["dni"]/1000, w["dhi"]/1000, w["temp"]/40, w["cloud"]/100,
                        w["ghi_cs"]/1000, w["cosz"]], -1).astype(np.float32) for c, w in WX.items()}
    S.update(dict(own_month=own_month, own_ratio=own_ratio, month=month, TIME=TIME, WXN=WXN))
    return S

def build(info, X_rep=None, X_true=None, agg="median"):
    """Reported (possibly cheated) values replace honest ones first, so neighbour statistics see the cheating.
       The house's own reported value is never an input."""
    cube = S["honest"].copy(); CI, DATES = S["CI"], S["DATES"]
    r_ci = info.customer.map(CI).to_numpy(); r_di = ((info.date - DATES[0]).dt.days).to_numpy()
    if X_rep is not None:
        ok = ~info.fault.values; cube[r_ci[ok], r_di[ok]] = X_rep[ok]
    med, iqr = nb_stats(cube, agg)
    F = np.empty((len(info), 48, len(CHANNELS)), np.float32)
    F[..., 0] = np.nan_to_num(med[r_ci, r_di]); F[..., 1] = np.nan_to_num(iqr[r_ci, r_di])
    cells = np.array([S["CELL"][c] for c in info.customer.values])
    for cell in np.unique(cells):
        s = cells == cell; F[s, :, 2:9] = S["WXN"][cell][r_di[s]]
    F[..., 9] = S["own_month"][r_ci, S["month"][r_di] - 1]; F[..., 10] = S["own_ratio"][r_ci]
    F[..., 11:15] = S["TIME"][r_di]
    hon = S["honest"][r_ci, r_di]
    Yrep = np.nan_to_num((X_rep if X_rep is not None else hon).astype(np.float32))
    Ytrue = np.nan_to_num((X_true if X_true is not None else hon).astype(np.float32))
    return F, Ytrue, Yrep