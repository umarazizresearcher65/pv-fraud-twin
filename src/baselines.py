"""Supervised baselines (need theft labels) + helpers."""
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import average_precision_score

def hourly(x): return x.reshape(len(x), 24, 2).sum(-1)          # 48 half-hours -> 24 hours

# ---------- input builders ----------
def inputs_seg(B):        # paper 1: [pop. load, load, reported gen, pop. reported gen] hourly + temp stats
    S = np.stack([hourly(B["AggL"]), hourly(B["L"]), hourly(B["R"]) * 10, hourly(B["AggR"]) * 10], 1)
    return [S.astype(np.float32), B["TSTAT"].astype(np.float32)]
def inputs_p2(B):         # paper 2: reported PV sequence + irradiance (GHI, DNI, DHI)
    return [(B["R"][..., None] * 10).astype(np.float32), B["IRR"].astype(np.float32)]
def inputs_seq(B):        # generic LSTM / Transformer: PV + irradiance as 4 channels
    return [np.concatenate([B["R"][..., None] * 10, B["IRR"]], -1).astype(np.float32)]

# ---------- paper 1: Smart Energy Guardian ----------
class SEG(nn.Module):
    def __init__(self, ch=32, hid=64):
        super().__init__()
        self.c14 = nn.Conv2d(1, ch, (1, 4), padding="same")      # one series, 4-hour window
        self.c24 = nn.Conv2d(1, ch, (2, 4), padding="same")      # two neighbouring series, 4-hour window
        self.pool = nn.MaxPool2d((1, 2))
        self.lstm = nn.LSTM(2 * ch * 4, hid, batch_first=True)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, 4, 128, 0.1, batch_first=True), 2)
        self.temp = nn.Sequential(nn.Linear(5, 16), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(hid + 16, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    def forward(self, S, T):
        x = S[:, None]
        x = torch.cat([Fn.relu(self.c14(x)), Fn.relu(self.c24(x))], 1)
        x = self.pool(x).permute(0, 3, 1, 2).flatten(2)
        x, _ = self.lstm(x)
        x = self.tr(x).mean(1)
        return self.out(torch.cat([x, self.temp(T)], 1)).squeeze(1)

# ---------- paper 2: local model (LSTM PV + CNN-LSTM irradiance + self/cross attention) ----------
class CoAttn(nn.Module):
    def __init__(self, hid=128, heads=4):
        super().__init__()
        self.pv = nn.LSTM(1, hid, batch_first=True)
        self.irr_cnn = nn.Conv1d(3, 64, 3, padding=1)
        self.irr = nn.LSTM(64, hid, batch_first=True)
        self.sa_p = nn.MultiheadAttention(hid, heads, batch_first=True, dropout=0.1)
        self.sa_i = nn.MultiheadAttention(hid, heads, batch_first=True, dropout=0.1)
        self.ca_p = nn.MultiheadAttention(hid, heads, batch_first=True, dropout=0.1)
        self.ca_i = nn.MultiheadAttention(hid, heads, batch_first=True, dropout=0.1)
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(hid) for _ in range(4))
        self.out = nn.Sequential(nn.Linear(48 * 2 * hid, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
    def forward(self, P, I):
        hp, _ = self.pv(P)
        hi, _ = self.irr(Fn.relu(self.irr_cnn(I.transpose(1, 2))).transpose(1, 2))
        hp = self.n1(hp + self.sa_p(hp, hp, hp)[0]); hi = self.n2(hi + self.sa_i(hi, hi, hi)[0])
        cp = self.n3(hp + self.ca_p(hp, hi, hi)[0]); ci = self.n4(hi + self.ca_i(hi, hp, hp)[0])
        return self.out(torch.cat([cp, ci], -1).flatten(1)).squeeze(1)

# ---------- generic classifiers ----------
class LSTMClf(nn.Module):
    def __init__(self, inp=4, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(inp, hid, num_layers=2, batch_first=True, dropout=0.1); self.out = nn.Linear(hid, 1)
    def forward(self, X):
        h, _ = self.lstm(X); return self.out(h[:, -1]).squeeze(1)
class TransClf(nn.Module):
    def __init__(self, inp=4, d=64):
        super().__init__()
        self.emb = nn.Linear(inp, d); self.pos = nn.Parameter(torch.zeros(1, 48, d))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True), 2)
        self.out = nn.Linear(d, 1)
    def forward(self, X):
        return self.out(self.tr(self.emb(X) + self.pos).mean(1)).squeeze(1)

MODELS = {"SEG_paper1": (SEG, inputs_seg), "CoAttn_paper2": (CoAttn, inputs_p2),
          "LSTM": (LSTMClf, inputs_seq), "Transformer": (TransClf, inputs_seq)}

def n_params(m): return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def predict(model, arrs, bs=2048, device="cuda"):
    model.eval(); out = []
    for i in range(0, len(arrs[0]), bs):
        out.append(torch.sigmoid(model(*[torch.from_numpy(a[i:i + bs]).to(device) for a in arrs])).cpu().numpy())
    return np.concatenate(out)

def train_clf(name, arrs, y, val_mask, epochs=20, bs=256, lr=1e-3, patience=4, seed=42, device="cuda"):
    torch.manual_seed(seed); np.random.seed(seed)
    cls, _ = MODELS[name]; model = cls().to(device)
    tr_a = [a[~val_mask] for a in arrs]; va_a = [a[val_mask] for a in arrs]
    ytr = torch.from_numpy(y[~val_mask].astype(np.float32)).to(device); yva = y[val_mask]
    pos_w = torch.tensor((len(ytr) - ytr.sum().item()) / max(ytr.sum().item(), 1), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)                # handles class imbalance
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    T = [torch.from_numpy(a).to(device) for a in tr_a]
    best, best_state, wait, t0 = -1, None, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(ytr), device=device)
        for i in range(0, len(ytr), bs):
            idx = perm[i:i + bs]
            loss = lossf(model(*[t[idx] for t in T]), ytr[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ap = average_precision_score(yva, predict(model, va_a, device=device))
        if ap > best + 1e-4: best, best_state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state)
    return model, best, ep, time.time() - t0