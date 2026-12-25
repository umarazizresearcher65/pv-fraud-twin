"""Small TCN 'honest twin': predicts low/middle/high (10/50/90%) expected PV output for each half hour."""
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

QUANTILES = (0.1, 0.5, 0.9)
YSCALE = 10.0                       # targets (0-0.5 kWh/kWp) are x10 for easier training

class ResBlock(nn.Module):
    def __init__(self, ch, dil, k=3, drop=0.1):
        super().__init__()
        pad = dil * (k - 1) // 2    # "same" padding -> output length stays 48
        self.c1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        h = self.drop(Fn.gelu(self.c1(x)))
        h = self.drop(Fn.gelu(self.c2(h)))
        return x + h                # residual connection

class TCN(nn.Module):
    def __init__(self, in_ch, ch=32, dils=(1, 2, 4, 8), k=3, drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, ch, 1)
        self.blocks = nn.Sequential(*[ResBlock(ch, d, k, drop) for d in dils])
        self.head = nn.Conv1d(ch, 3, 1)
    def forward(self, x):                           # x: (batch, 48, channels)
        h = self.blocks(self.inp(x.transpose(1, 2)))
        o = self.head(h).transpose(1, 2)            # (batch, 48, 3)
        mid = o[..., 1]                             # quantiles can never cross:
        lo = mid - Fn.softplus(o[..., 0])           #   low  = middle - positive gap
        hi = mid + Fn.softplus(o[..., 2])           #   high = middle + positive gap
        return torch.stack([lo, mid, hi], -1)

def pinball(pred, y, qs=QUANTILES):
    loss = 0.0
    for i, q in enumerate(qs):
        e = y - pred[..., i]
        loss = loss + torch.maximum(q * e, (q - 1) * e).mean()
    return loss / len(qs)

def n_params(model): return sum(p.numel() for p in model.parameters())

@torch.no_grad()
def predict(model, X, use_ch=None, bs=4096, device="cuda"):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = np.asarray(X[i:i + bs], dtype=np.float32)
        if use_ch is not None: xb = xb[..., use_ch]
        out.append(model(torch.from_numpy(xb).to(device)).cpu().numpy())
    return np.concatenate(out) / YSCALE             # back to kWh/kWp per half hour

def train_tcn(Xtr, Ytr, Xva, Yva, use_ch=None, epochs=40, bs=256, lr=1e-3,
              patience=6, seed=42, device="cuda", verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    if use_ch is not None: Xtr, Xva = Xtr[..., use_ch], Xva[..., use_ch]
    model = TCN(Xtr.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    Xt = torch.from_numpy(Xtr.astype(np.float32)).to(device)
    Yt = torch.from_numpy(Ytr.astype(np.float32) * YSCALE).to(device)
    Xv = torch.from_numpy(Xva.astype(np.float32)).to(device)
    Yv = torch.from_numpy(Yva.astype(np.float32) * YSCALE).to(device)
    best, best_state, wait, hist = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(Xt), device=device); tl = 0.0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            loss = pinball(model(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += loss.item() * len(idx)
        model.eval(); vl, vmae = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(Xv), 4096):
                p = model(Xv[i:i + 4096]); y = Yv[i:i + 4096]
                vl += pinball(p, y).item() * len(y)
                vmae += (p[..., 1] - y).abs().mean().item() * len(y)
        vl /= len(Xv); vmae = vmae / len(Xv) / YSCALE
        sched.step(vl); hist.append((ep, tl / len(Xt), vl, vmae))
        if verbose:
            print(f"epoch {ep:2d} | train loss {tl/len(Xt):.4f} | val loss {vl:.4f} | val MAE {vmae:.4f} "
                  f"| lr {opt.param_groups[0]['lr']:.1e} | {time.time()-t0:.0f}s")
        if vl < best - 1e-5: best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                if verbose: print(f"early stop at epoch {ep} (best val loss {best:.4f})")
                break
    model.load_state_dict(best_state)
    return model, hist, time.time() - t0