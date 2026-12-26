"""The lap driven live: the brain looks at the car and picks its own keys every 0.01 s, from the start line to the finish.
Nothing here plays saved keys back in "drive".
  python live.py show RUN.npy     the run is played once; what the AI senses at every 0.01 s is saved (live/lesson.npz)
  python live.py teach            a COPY of the brain studies that lesson (live/brain.npy); needs no game
  python live.py drive [N] [SPEED]    that brain drives N laps by itself
Training must be stopped first for show and drive."""
import os, sys, time
import numpy as np
from types import SimpleNamespace as NS
from config import ROOT
sys.path.append(str(ROOT / "tmai"))
from brute import Brute, D, NONE
from car import Car
from config import CFG
from track import N_PREV

OUT = D / "live"; LESSON, BRAIN = OUT / "lesson.npz", OUT / "brain.npy"


class Live(Brute):
    """One source run (show) or none (drive). Same senses both times, by the same code."""
    def __init__(self, keys, laps, view):
        super().__init__([("lap", [] if keys is None else keys, None)] * laps, view=view)
        self.keys, self.rows, self.laps = keys, [], []
        if keys is None: self.brain.load(np.load(BRAIN).astype(np.float32))

    def on_run_step(self, i, t):
        if self.mode != "drive": return super().on_run_step(i, t)
        self.steps += 1
        try: self.tick(i, t)
        except Exception:
            import traceback; traceback.print_exc(); self.mode, self.stop = "new", True

    def next(self, i): self.stop = True; self.mode = "wait"; i.set_speed(1); i.give_up()

    def on_checkpoint_count_changed(self, i, cur, target):
        if self.rewinding or cur != target: return
        ms = i.get_simulation_state().race_time if self.mode == "drive" else None
        self.rewind(i, self.home); self.finish(ms); self.mode = "new"

    def begin(self, i, s, k, act, chain):
        self.rewind(i, self.home); i.clear_event_buffer()
        self.k, self.idx, self.p, self.used, self.sent, self.mode = 0, 0, 0.0, [], None, "drive"
        self.tick(i, 0, self.home); i.set_speed(self.view.speed)

    def tick(self, i, t, state=None):
        car = Car((state or i.get_simulation_state()).data); k = self.k
        self.idx, p = self.T.locate(car.pos, self.idx); self.p = max(self.p, min(p, self.p + 8))
        u = self.used[::-1][4::5][:N_PREV][::-1]                 # its own keys 0.05, 0.10, 0.15 and 0.20 s ago
        core, look = self.T.sense(car, self.idx, p, ([NONE] * N_PREV + u)[-N_PREV:])
        if self.keys is not None: a = int(self.keys[k]) if k < len(self.keys) else NONE
        else:
            a = int(self.brain.values(core, look).argmax())
            off = car.pos - self.T.line[self.idx]
            if t > 25000 or np.hypot(off[0], off[2]) > CFG["off_m"] or car.pos[1] < self.T.floor[self.idx] - 5:
                self.finish(None); self.mode = "new"; return
        self.rows.append((core, look, a)); self.used.append(a); self.k += 1
        if a != self.sent: self.press(i, a); self.sent = a

    def finish(self, ms):
        self.laps.append((ms, np.array(self.used, np.uint8), round(self.p)))
        print("finish", ms, f"after {self.p:.0f} m,", self.k, "decisions", flush=True)


def game(keys, laps, speed):
    from train import TMInterface, game_slot, release
    v = NS(connected=True, train_s=0.0, speed=speed, applied_speed=None, keys_now=(), est=1e9, finishes=[], best_ms=10**9, tried=0)
    b = Live(keys, laps, v); k = TMInterface(game_slot()); k.register(b); t = time.time()
    while not b.idle and time.time() - t < 60 * laps + 30: time.sleep(.05)
    release(k); return b


def teach():
    import torch
    from net import Driver, Net, flat
    z = np.load(LESSON); core, look, act = z["core"], z["look"], z["act"]
    x = torch.tensor(np.concatenate([core, look, np.ones((len(act), 1), np.float32)], 1), device="cuda"); y = torch.tensor(act.astype(np.int64), device="cuda")
    net, old = Net().cuda(), Net().cuda()
    for n in (net, old): n.load_state_dict(torch.load(D / "latest.pt", weights_only=True)["net"])
    before = (old(x).mean(2).argmax(1) == y).float().mean().item()
    m = torch.load(D / "memory.pt", weights_only=True, mmap=True); j = torch.randint(m["n"], (200_000,)).sort().values   # what it already knows, so it doesn't forget
    keep = torch.cat([m["core"][j], m["look"][j].float(), torch.ones(len(j), 1)], 1).cuda(); del m
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4); t0 = time.time(); steps = 12000; clean = 0
    for n in range(steps):
        for g in opt.param_groups: g["lr"] = 1e-4 * (1 - n / steps) + 1e-6
        q = net(x).mean(2); right = q.gather(1, y[:, None]); gap = (q + .02 - right); gap.scatter_(1, y[:, None], 0)     # the right key must win clearly
        s = keep[torch.randint(len(keep), (1024,), device="cuda")]
        with torch.no_grad(): was = old(s)
        lesson = gap.clamp(min=0).max(1).values; loss = lesson.mean() * 10 + (lesson ** 2).sum() + (net(s) - was).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if n % 500 == 0:
            wrong = int((q.argmax(1) != y).sum()); print(f"{n} | {wrong} of {len(y)} wrong | smallest lead {(.02 - lesson.max()).item():+.4f} | {time.time() - t0:.0f} s", flush=True)
            clean = clean + 1 if wrong == 0 and lesson.max() < .012 else 0
            if clean >= 2: break
    w = flat(net); np.save(BRAIN, w); d = Driver(); d.load(w)
    v = np.array([d.values(c, l) for c, l in zip(core, look)]); two = np.sort(v, 1)
    with torch.no_grad(): same = (net(keep[:20000]).mean(2).argmax(1) == old(keep[:20000]).mean(2).argmax(1)).float().mean().item()
    print(f"picked the lap's key: {before:.1%} before, {(v.argmax(1) == act).mean():.2%} now (driving version, {(v.argmax(1) != act).sum()} wrong) | smallest lead {(two[:, -1] - two[:, -2]).min():.4f} | everywhere else it still picks the same key {same:.0%} of the time", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); what = sys.argv[1]
    if what == "teach": teach()
    elif what == "show":
        b = game(np.load(sys.argv[2]), 1, 5); ms = b.laps[0][0]
        np.savez(LESSON, core=np.array([r[0] for r in b.rows]), look=np.array([r[1] for r in b.rows]), act=np.array([r[2] for r in b.rows], np.uint8), ms=ms); print("lesson saved,", len(b.rows), "moments,", ms, flush=True); os._exit(0)
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 3; b = game(None, n, float(sys.argv[3]) if len(sys.argv) > 3 else 5)
        for ms, u, _ in b.laps:
            if ms: np.save(OUT / f"{ms / 1000:06.2f}s_live.npy", u)
        os._exit(0)
