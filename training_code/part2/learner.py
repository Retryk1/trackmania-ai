"""The learning half: keeps the last few million moments on the graphics card and studies them."""
import json
import time

import numpy as np
import torch

from config import CFG, at
from net import Net, Q, flat
from track import N_CORE, N_LOOK

CRASH, FINISH = 0, 1
CEIL = 0.1             # the best a moment can really be worth: metres earn less than the time they take


class Memory:
    """A ring of moments. Runs are stored in order, so 'what happened next' is simply the next row."""
    def __init__(self, size, length, dev="cuda"):
        self.size, self.length, self.dev, self.n, self.head = size, length, dev, 0, 0
        z = lambda *s, t=torch.float32: torch.zeros(size, *s, dtype=t, device=dev)
        self.core, self.look = z(N_CORE), z(N_LOOK, t=torch.float16)
        self.act, self.greedy, self.kind = z(t=torch.int64), z(t=torch.bool), z(t=torch.int8)
        self.p, self.t = z(), z()                                # best metres so far, race time (ms)
        self.left, self.end_p, self.end_t = z(t=torch.int32), z(), z()   # decisions until the run ended, and how

    def add(self, r):
        k = len(r["act"])
        if not all(np.isfinite(np.asarray(r[x], np.float32)).all() for x in ("core", "look", "p", "t", "end_p", "end_t")):
            return print("Threw away a run with impossible numbers", flush=True)
        i = (self.head + torch.arange(k, device=self.dev)) % self.size
        g = lambda a, t: torch.as_tensor(np.asarray(a), device=self.dev).to(t)
        self.core[i], self.look[i] = g(r["core"], torch.float32), g(r["look"], torch.float16)
        self.act[i], self.greedy[i] = g(r["act"], torch.int64), g(r["greedy"], torch.bool)
        self.p[i], self.t[i] = g(r["p"], torch.float32), g(r["t"], torch.float32)
        self.left[i] = torch.arange(k, 0, -1, device=self.dev, dtype=torch.int32)
        self.kind[i] = FINISH if r["finish"] else CRASH
        self.end_p[i], self.end_t[i] = self.length if r["finish"] else float(r["end_p"]), float(r["end_t"])
        self.head = (self.head + k) % self.size
        self.n = min(self.n + k, self.size)

    PARTS = ("core", "look", "act", "greedy", "kind", "p", "t", "left", "end_p", "end_t")

    def save(self, f):
        """So a restart keeps what it has recently lived through."""
        tmp = f.with_suffix(".tmp")
        torch.save(dict(n=self.n, head=self.head, **{k: getattr(self, k)[:self.n].cpu() for k in self.PARTS}), tmp)
        tmp.replace(f)

    def load(self, f):
        s = torch.load(f, weights_only=True)
        self.n, self.head = s["n"], s["head"]
        for k in self.PARTS:
            getattr(self, k)[:self.n] = s[k].to(self.dev)

    def sample(self, b):
        i = torch.randint(self.n, (b,), device=self.dev)
        return self.lesson(i, torch.randint(1, CFG["horizon"] + 1, (b,), device=self.dev))

    def lesson(self, i, h):
        """For moment i with h decisions left to live: reward over the next few steps, and where it ended up.

        The steps stop early at the end of the 7 seconds, at the end of the run, and before any random
        (non-greedy) choice, so luck and mistakes aren't blamed on this choice."""
        n = torch.ones_like(i)
        for k in range(1, CFG["n_step"]):
            n += ((n == k) & (self.left[i] > k) & self.greedy[(i + k) % self.size]).long()
        n = torch.minimum(n, h)
        over = self.left[i] <= n                                 # the run ended inside these steps
        j = (i + torch.where(over, 0, n)) % self.size
        fin = over & (self.kind[i] == FINISH)
        crash = over & ~fin
        p1 = torch.where(over, self.end_p[i], self.p[j])
        ms = torch.where(fin, self.end_t[i] - self.t[i], n * float(CFG["decide_ms"]))    # exact finish time
        ms = torch.where(crash, h * float(CFG["decide_ms"]), ms)   # crashing = standing still for the rest
        r = CFG["per_m"] * (p1 - self.p[i]) - CFG["per_ms"] * ms
        go = ~over & (h > n)
        return self.x(i, h), self.act[i], r, go, self.x(j, h - n)

    def x(self, i, h):
        return torch.cat([self.core[i], self.look[i].float(), h[:, None] / CFG["horizon"]], 1)


class Learner:
    def __init__(self, length, dev="cuda", buffer=None):
        self.net, self.target = Net().to(dev), Net().to(dev)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, eps=1e-4, weight_decay=1e-3, fused=dev == "cuda")
        self.mem = Memory(buffer or CFG["buffer"], length, dev)
        self.tau = ((torch.arange(Q, device=dev) + 0.5) / Q)[None, :, None]
        self.seen = self.updates = 0
        self.loss = 0.0

    def add(self, run):
        self.mem.add(run)
        self.seen += len(run["act"])

    @staticmethod
    def possible(v, x):
        """Keeps expectations to what can really happen: never better than CEIL, never worse than standing still for the
        time left. Without this one wild guess (+35) fed on itself and ruined the brain twice (23 Dec)."""
        left = x[:, -1:] * CFG["horizon"] * CFG["decide_ms"] * CFG["per_ms"]
        return torch.minimum(torch.maximum(v, -left), torch.full_like(left, CEIL))

    def step(self):
        lr = at(CFG["lr"], self.seen)
        for g in self.opt.param_groups:
            g["lr"] = lr
        x, a, r, go, x2 = self.mem.sample(CFG["batch"])
        row = torch.arange(len(a), device=a.device)
        with torch.no_grad():
            best = self.net(x2).mean(2).argmax(1)
            goal = r[:, None] + go[:, None] * self.possible(self.target(x2)[row, best], x2)
        d = goal[:, None, :] - self.net(x)[row, a][:, :, None]   # (batch, my guesses, what really happened)
        k = CFG["kappa"]
        hub = torch.where(d.abs() < k, 0.5 * d * d / k, d.abs() - 0.5 * k)
        loss = ((self.tau - (d < 0).float()).abs() * hub).mean(2).sum(1).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(self.net.parameters(), CFG["clip"])
        for p in self.net.parameters():                          # an impossible lesson changes nothing
            p.grad.mul_(torch.isfinite(size)).nan_to_num_(0, 0, 0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.net.parameters()), CFG["tau"])
        self.updates += 1
        if self.updates % 100 == 0:
            self.loss = float(loss.detach())

    def save(self, f):
        if not np.isfinite(flat(self.net)).all():                # never over a good one
            return print("Problem: the brain has impossible numbers, NOT saved", flush=True)
        tmp = f.with_suffix(".tmp")
        torch.save(dict(net=self.net.state_dict(), target=self.target.state_dict(), opt=self.opt.state_dict(),
                        seen=self.seen, updates=self.updates), tmp)
        tmp.replace(f)

    def load(self, f):
        s = torch.load(f, weights_only=True)
        self.net.load_state_dict(s["net"]); self.target.load_state_dict(s["target"]); self.opt.load_state_dict(s["opt"])
        self.seen, self.updates = s["seen"], s["updates"]


class Mailbox:
    """Hands the newest brain to the driver. The counter is odd while it is being written."""
    def __init__(self, ctx, n):
        self.w, self.v, self.seen, self.n = ctx.RawArray("f", n), ctx.RawValue("q", 0), ctx.RawValue("q", 0), n

    def send(self, w, seen):
        self.v.value += 1
        np.frombuffer(self.w, np.float32)[:] = w
        self.seen.value = seen
        self.v.value += 1

    def get(self, have):
        v = self.v.value
        if v == have or v % 2:
            return None, have
        w = np.frombuffer(self.w, np.float32).copy()
        return (w, v) if self.v.value == v else (None, have)


def loop(queue, box, stop, folder, length):
    L = Learner(length)
    f = folder / "latest.pt"
    if f.exists():
        L.load(f)
        if (folder / "memory.pt").exists():
            L.mem.load(folder / "memory.pt")
        print(f"Carrying on from {L.seen:,} moments, {L.mem.n:,} remembered", flush=True)
    box.send(flat(L.net), L.seen)
    start, u0, new, last, kept = time.time(), L.updates, 0, time.time(), time.time()
    wait = max(0, CFG["warmup"] - L.mem.n)
    while not stop.is_set():
        got = 0
        while got < 50 and not queue.empty():
            run = queue.get(); L.add(run); new += len(run["act"]); got += 1
        ready = L.mem.n >= CFG["warmup"]
        budget = (new - wait) * CFG["uses"] / CFG["batch"] - (L.updates - u0)
        if not ready or budget <= 0:
            time.sleep(0.002)
        else:
            for _ in range(min(50, int(budget) + 1)):
                L.step()
            box.send(flat(L.net), L.seen)
        if time.time() - last > 60:
            last = time.time()
            with open(folder / "learner.jsonl", "a") as o:
                o.write(json.dumps(dict(s=round(last - start), seen=L.seen, updates=L.updates, loss=round(L.loss, 4),
                                        behind=int(max(budget, 0)), lr=at(CFG["lr"], L.seen))) + "\n")
            L.save(f)
        if time.time() - kept > 3600:
            kept = time.time()
            L.save(folder / f"hourly_{int(kept // 3600) % 6}.pt")     # the last six hours of brains
            L.mem.save(folder / "memory.pt")
    L.save(f)
    L.mem.save(folder / "memory.pt")
