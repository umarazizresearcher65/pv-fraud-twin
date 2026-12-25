"""Integrated Gradients for the TCN honest twin: which inputs drove the twin's EXPECTED output."""
import numpy as np, torch
def integrated_gradients(model, X, weights, baseline, steps=32, bs=256, device="cuda"):
    """X (N,48,C); weights (N,48) = which half-hours to explain; baseline (48,C) = an 'average day'.
       Returns attributions (N,48,C) and the completeness error (should be small)."""
    model.eval(); out = np.zeros(X.shape, np.float32); err = []
    xb = torch.from_numpy(baseline.astype(np.float32)).to(device)[None]
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device)
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.asarray(X[i:i + bs], np.float32)).to(device)
        w = torch.from_numpy(np.asarray(weights[i:i + bs], np.float32)).to(device)
        g = torch.zeros_like(x)
        for a in alphas:
            xi = (xb + a * (x - xb)).requires_grad_(True)
            f = (model(xi)[..., 1] * w).sum()
            g += torch.autograd.grad(f, xi)[0]
        ig = (x - xb) * g / steps
        with torch.no_grad():
            fx = (model(x)[..., 1] * w).sum(1); f0 = (model(xb.expand_as(x))[..., 1] * w).sum(1)
            err.append(((ig.sum((1, 2)) - (fx - f0)).abs() / ((fx - f0).abs() + 1e-6)).cpu().numpy())
        out[i:i + bs] = ig.detach().cpu().numpy()
    return out, np.concatenate(err)