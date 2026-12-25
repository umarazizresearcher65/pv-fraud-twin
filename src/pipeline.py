"""C2 (per-customer conformal) + C3 (block-calibrated CUSUM) evaluation pipeline - shared by all later blocks."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef
SLOT_H = (np.arange(48) + 1) * 0.5
PRICE = np.where((SLOT_H > 12) & (SLOT_H <= 15), 2.0, 1.0)
K_DRIFT, BETA = 1.5, 0.05

def day_scores(P, Y, floor=0.005, use_width=True):
    lo, mid, hi = P[..., 0], P[..., 1], P[..., 2]
    sig = np.maximum((hi - lo) / 2.563, floor) if use_width else np.full_like(mid, max(floor, 0.02))
    light = (mid > 0.005) | (Y > 0.005)
    z = np.where(light, (Y - mid) / sig, 0.0)
    s_pos = np.clip(z, 0, None).sum(1)
    w = PRICE[None, :] * light
    s_rev = (w * (Y - mid)).sum(1) / np.sqrt((w ** 2 * sig ** 2).sum(1) + 1e-9)
    return s_pos, s_rev

def p_within(s, groups, ref_s=None, ref_groups=None):
    p = np.empty(len(s))
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        if ref_s is None:
            v = s[i]; n = len(v); p[i] = (n - np.searchsorted(np.sort(v), v, side="left")) / n
        else:
            ref = np.sort(ref_s[ref_groups == g]); n = len(ref)
            p[i] = (1 + n - np.searchsorted(ref, s[i], side="left")) / (n + 1)
    return p
def p_pooled(s, ref):
    ref = np.sort(ref); n = len(ref); return (1 + n - np.searchsorted(ref, s, side="left")) / (n + 1)
def combine(*ps):
    return np.minimum(1.0, len(ps) * np.minimum.reduce(ps)) if len(ps) > 1 else ps[0]
def conf_threshold(ref, alpha):
    n = len(ref); k = int(np.ceil((n + 1) * (1 - alpha))); return np.sort(ref)[min(k, n) - 1]

def cusum(p, k=K_DRIFT):
    x = -np.log(p); C = np.zeros_like(x); c = 0.0
    for i, v in enumerate(x): c = max(0.0, c + v - k); C[i] = c
    return C
def cusum_all(info, p, k=K_DRIFT):
    C = np.zeros(len(info)); order = np.lexsort((info.date.values, info.customer.values))
    cust = info.customer.values[order]
    starts = np.r_[0, np.where(cust[1:] != cust[:-1])[0] + 1, len(order)]
    for a, b in zip(starts[:-1], starts[1:]):
        idx = order[a:b]; C[idx] = cusum(p[idx], k)
    return C

def p_block(s, groups, dates, L):
    p = np.empty(len(s))
    for g_ in np.unique(groups):
        i = np.where(groups == g_)[0]; v = s[i]; dd = dates[i].astype("datetime64[D]").astype(int)
        far = np.abs(dd[:, None] - dd[None, :]) > L; ge = v[None, :] >= v[:, None]
        p[i] = (1 + (far & ge).sum(1)) / (1 + far.sum(1))
    return p
def choose_block(info, s, max_lag=60, thr=0.1):
    df = pd.DataFrame({"c": info.customer.values, "d": info.date.values, "s": s}); series = []
    for c, gg in df.groupby("c"):
        x = gg.set_index("d").s.asfreq("D"); series.append((x - x.mean()) / (x.std() + 1e-9))
    for lag in range(1, max_lag + 1):
        if np.nanmean([(x * x.shift(lag)).mean() for x in series]) < thr: return lag
    return max_lag

def customer_eval(info, p, H, good, k=K_DRIFT):
    I2 = info.assign(C=cusum_all(info, p, k))
    fa = I2[I2.y == 1].groupby("customer").date.min(); la = I2[I2.y == 1].groupby("customer").date.max()
    out = []
    for c, gg in I2.groupby("customer"):
        a = gg.loc[gg.C > H, "date"]; t = a.min() if len(a) else pd.NaT
        role = "thief" if c in fa.index else ("faulty" if c not in good else "honest")
        hit = role == "thief" and pd.notna(t) and fa[c] <= t <= la[c] + pd.Timedelta(days=30)
        out.append({"customer": c, "role": role, "alarm": t, "caught": hit,
                    "delay": (t - fa[c]).days if hit else np.nan, "cmax": gg.C.max()})
    return pd.DataFrame(out)

def day_metrics(p, info, good):
    ok = info.customer.isin(good).values & ~info.fault.values; y = info.y.values[ok]; s = -np.log(p[ok])
    out = {"ROC_AUC": roc_auc_score(y, s), "PR_AUC": average_precision_score(y, s)}
    for a in [0.01, 0.05]:
        fl = p[ok] <= a
        out.update({f"FAR@{a:.0%}": fl[y == 0].mean(), f"recall@{a:.0%}": fl[y == 1].mean(),
                    f"F1@{a:.0%}": f1_score(y, fl), f"MCC@{a:.0%}": matthews_corrcoef(y, fl)})
    return out
def kind_recall(p, info, good, a=0.01):
    ok = info.customer.isin(good).values & ~info.fault.values
    return {k: (p <= a)[ok & (info.kind.values == k)].mean() for k in sorted(set(info.kind.values[info.y.values == 1]))}

def run_detector(cal, test, good, score_fn, mondrian=True, block=True, extra_tests=()):
    """cal/test = (P, Y, info). score_fn(P, Y) -> tuple of daily scores.
       Returns (metrics dict, per-attack recall dict, test p-values)."""
    (Pc, Yc, Ic), (Pt, Yt, It) = cal, test
    sc, st = score_fn(Pc, Yc), score_fn(Pt, Yt); gc, gt = Ic.customer.values, It.customer.values
    if mondrian:
        pt = combine(*[p_within(a, gt, b, gc) for a, b in zip(st, sc)])
        if block:
            L = max(choose_block(Ic, s) for s in sc); pc = combine(*[p_block(s, gc, Ic.date.values, L) for s in sc])
        else:
            L = 0; pc = combine(*[p_within(s, gc) for s in sc])
    else:
        pt = combine(*[p_pooled(a, b) for a, b in zip(st, sc)]); L = 0
        pc = combine(*[p_pooled(s, s) for s in sc])            # one shared threshold for everyone
    H = conf_threshold(pd.Series(cusum_all(Ic, pc)).groupby(gc).max().values, BETA)
    R = customer_eval(It, pt, H, good); th = R[R.role == "thief"]; n_th = len(th)
    top = set(R[R.role != "faulty"].sort_values("cmax", ascending=False).customer.head(n_th))
    res = {**day_metrics(pt, It, good), "block_L": L, "thieves_caught": th.caught.mean(),
           "median_delay": th.delay.median(), "honest_alarmed": R.loc[R.role == "honest", "alarm"].notna().mean(),
           "faulty_alarmed": R.loc[R.role == "faulty", "alarm"].notna().mean(),
           f"precision@top{n_th}": len(top & set(th.customer)) / max(n_th, 1)}
    kinds = kind_recall(pt, It, good)
    for name, (P2, Y2, I2) in extra_tests:
        s2 = score_fn(P2, Y2); p2 = combine(*[p_within(a, I2.customer.values, b, gc) for a, b in zip(s2, sc)])
        m = day_metrics(p2, I2, good); res[f"{name}_ROC_AUC"] = m["ROC_AUC"]; res[f"{name}_PR_AUC"] = m["PR_AUC"]
    return res, kinds, pt

def twin_accuracy(P, Ytrue, info, good):
    d = (Ytrue.sum(1) > 0) & info.customer.isin(good).values
    mae = np.abs(P[..., 1] - Ytrue)[d].mean()
    r2 = 1 - ((P[..., 1] - Ytrue)[d] ** 2).sum() / ((Ytrue[d] - Ytrue[d].mean()) ** 2).sum()
    cov = ((Ytrue >= P[..., 0]) & (Ytrue <= P[..., 2]))[d].mean()
    return {"twin_MAE": mae, "twin_R2": r2, "twin_cover_10_90": cov}