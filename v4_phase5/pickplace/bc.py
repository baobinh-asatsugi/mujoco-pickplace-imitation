"""Behaviour-cloning MLP policy."""
import numpy as np
import torch
from torch import nn

from .env import flat_obs


class MLP(nn.Module):
    def __init__(self, in_dim=28, out_dim=4, hidden=256, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers += [nn.Linear(d, out_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def set_norm(self, X):
        self.mu.copy_(torch.as_tensor(X.mean(0)))
        self.sd.copy_(torch.as_tensor(X.std(0) + 1e-3))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


class BCPolicy:
    def __init__(self, model, name="bc"):
        self.model = model.eval()
        self.name = name

    @classmethod
    def load(cls, path, name="bc"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = MLP(**ck["arch"])
        m.load_state_dict(ck["state_dict"])
        return cls(m, name)

    def reset(self, seed=None):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        x = torch.from_numpy(flat_obs(obs)).unsqueeze(0)
        a = self.model(x)[0].numpy()
        return a.astype(np.float32)


def train(X, Y, Xv, Yv, epochs=None, steps=2400, lr=1e-3, batch=256, seed=0, hidden=256, depth=3, log=None):
    """Plain MSE regression onto expert actions with a fixed gradient-step budget
    (so small and large datasets get the same optimisation effort). Returns (model, arch, history)."""
    if epochs is None:
        epochs = max(1, -(-steps // -(-len(X) // batch)))
    torch.manual_seed(seed)
    arch = dict(in_dim=X.shape[1], out_dim=Y.shape[1], hidden=hidden, depth=depth)
    m = MLP(**arch)
    m.set_norm(X)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    Xvt, Yvt = torch.as_tensor(Xv), torch.as_tensor(Yv)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = ((m(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        m.eval()
        with torch.no_grad():
            vl = ((m(Xvt) - Yvt) ** 2).mean().item()
        hist.append({"epoch": ep + 1, "train_mse": tot / len(Xt), "val_mse": vl})
        if log and (ep % max(1, epochs // 6) == 0 or ep == epochs - 1):
            log(f"epoch {ep + 1:3d} train_mse {tot / len(Xt):.5f} val_mse {vl:.5f}")
    m.eval()
    return m, arch, hist
