"""The brain: 3 layers of 1,024 cells. Torch version to learn with, plain numpy version to drive with."""
import numpy as np
import torch
from torch import nn

from config import CFG
from track import ACTIONS, N_IN

A, Q = len(ACTIONS), CFG["quantiles"]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        size = (N_IN, *CFG["layers"])
        self.fc = nn.ModuleList(nn.Linear(a, b) for a, b in zip(size, size[1:]))
        self.norm = nn.ModuleList(nn.LayerNorm(b) for b in size[1:])
        self.out = nn.Linear(size[-1], (A + 1) * Q)              # how good is this moment + each key choice

    def forward(self, x):
        for f, n in zip(self.fc, self.norm):
            x = nn.functional.leaky_relu(n(f(x)), 0.01)
        o = self.out(x).view(-1, A + 1, Q)
        return o[:, :1] + o[:, 1:] - o[:, 1:].mean(1, keepdim=True)     # (batch, action, quantile)


def count():
    return sum(p.numel() for p in Net().parameters())


def flat(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()]).cpu().numpy()


class Driver:
    """The same brain for the game loop: one decision at a time on the processor."""
    def __init__(self):
        self.shapes = [tuple(p.shape) for p in Net().parameters()]
        self.n = sum(int(np.prod(s)) for s in self.shapes)
        torch.set_num_threads(1)

    def load(self, w):
        parts, i = [], 0
        for s in self.shapes:
            k = int(np.prod(s)); parts.append(torch.from_numpy(w[i:i + k].reshape(s).copy())); i += k
        n = len(CFG["layers"])
        self.fc = [(parts[2 * i], parts[2 * i + 1]) for i in range(n)]
        self.norm = [(parts[2 * n + 2 * i], parts[2 * n + 2 * i + 1]) for i in range(n)]
        self.out = (parts[4 * n], parts[4 * n + 1])

    @torch.inference_mode()
    def values(self, core, look):
        x = torch.from_numpy(np.concatenate([core, look, np.ones(1, np.float32)]))
        for (w, b), (g, c) in zip(self.fc, self.norm):
            x = torch.mv(w, x).add_(b)
            x = torch.nn.functional.leaky_relu((x - x.mean()) / torch.sqrt(x.var(correction=0) + 1e-5) * g + c, 0.01)
        o = (torch.mv(self.out[0], x) + self.out[1]).view(A + 1, Q).mean(1).numpy()
        return o[0] + o[1:] - o[1:].mean()
