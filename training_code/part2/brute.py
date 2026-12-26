"""Brute force on the hill: takes the AI's own best runs, changes a few keys between 480 and 800 m, and keeps what is
faster at 950 m. The AI's own brain drives the rest. The record's keys and line are never used.
Training must be stopped first. Opens the usual panel and graph; close the panel (or stop.py) to end.   python brute.py MINUTES"""
import json, os, sys, time
import tkinter as tk
from types import SimpleNamespace as NS
from tminterface.client import Client
import numpy as np
from config import CFG, ROOT
sys.path.append(str(ROOT / "tmai"))
from actor import Actor
from car import Car
from panel import ControlPanel, FinishGraph
from net import Driver
from track import ACTIONS, KEYS, N_PREV, Track
from train import TMInterface, game_slot, release

D = ROOT / "runs/a03_part2"; OUT = D / "brute"; NONE = 3
A, Z, GATE = 450, 800, 950
KMH = 7.0                                                        # 1 km/h more at 950 m is worth about 7 ms at the finish


class Brute(Client):
    def __init__(self, sources, seed=None, view=None):
        super().__init__()
        self.T, self.rng, self.brain = Track(), np.random.default_rng(seed), Driver()
        self.brain.load(np.load(sorted((D / "brains").glob("*.npy"))[0]).astype(np.float32))
        self.todo = list(sources); self.chains = []; self.home = None
        self.mode, self.steps, self.stop, self.idle, self.rewinding = "new", 0, False, False, False
        self.tries = self.past = 0; self.best_ms = None; self.log = []; self.src = None; self.tops = []; self.view, self.wall, self.out, self.speed = view, None, [], None; self.fast = 0.0

    def on_registered(self, i): pass
    def on_deregistered(self, i): pass

    def press(self, i, a):
        i.set_input_state(sim_clear_buffer=False, **{k: bool(v) for k, v in zip(KEYS, ACTIONS[a])})

    def rewind(self, i, s):
        self.rewinding = True
        try: i.rewind_to_state(s)
        finally: self.rewinding = False

    def on_run_step(self, i, t):
        self.steps += 1; V = self.view; V.connected = True; now = time.perf_counter()
        if self.mode == "drive":
            V.train_s += min(now - self.wall, 1.0) if self.wall else 0
            if V.speed != self.speed: self.speed = V.speed; i.set_speed(self.speed); V.applied_speed = self.speed
        self.wall = now
        if self.mode in ("new", "next"):
            if self.stop or self.home is None or self.todo:      # source runs are always played from a proper restart
                self.mode = "wait"; self.speed = 1 if self.stop else V.speed; i.set_speed(self.speed); return i.give_up()
            return self.next(i)
        if self.mode == "wait":
            if t < 0: self.press(i, NONE); return
            if t != 0: return
            if self.home is None: self.home = i.get_simulation_state()
            if self.stop: self.idle, self.mode = True, "parked"; return
            self.src = self.todo.pop(0)
            return self.begin(i, dict(t=0, idx=0, p=0.0), 0, list(self.src[1]), None)
        if self.mode == "drive" and (t - self.t0) % CFG["decide_ms"] == 0: self.decide(i, t)

    def begin(self, i, s, k, act, chain):
        """drive from decision k with these keys"""
        self.rewind(i, s.get("state", self.home)); i.clear_event_buffer()
        self.t0, self.k, self.idx, self.p, self.act, self.chain = s["t"], k, s["idx"], s["p"], act, chain
        self.rec, self.gate, self.run_on, self.last = {}, None, chain is None, None
        self.used = act[:k]; self.sent = None; self.mode = "drive"
        self.decide(i, s["t"], s.get("state", self.home))

    def decide(self, i, t, state=None):
        state = state or i.get_simulation_state(); car = Car(state.data); T = self.T
        self.idx, p = T.locate(car.pos, self.idx); self.p = max(self.p, min(p, self.p + 8))
        off = car.pos - T.line[self.idx]; v = float(np.linalg.norm(car.vel_w)) * 3.6
        if np.hypot(off[0], off[2]) > CFG["off_m"] or car.pos[1] < T.floor[self.idx] - 5 or t > 25000 or (self.p > 560 and v < 230):
            return self.over(i, None)
        if A - 60 < self.p < Z + 20: self.rec[self.k] = dict(state=state, t=t, idx=self.idx, p=self.p)
        if self.gate is None and self.p >= GATE:
            p0, t0, v0 = self.last; f = (GATE - p0) / (self.p - p0)
            self.gate = (t0 + f * (t - t0), v0 + f * (v - v0))
            self.score = self.gate[0] - KMH * self.gate[1]; self.past += 1
            if self.chain is not None and not (self.score < self.chain["score"] + 2 and self.score < min(self.top() + 12, 1e9) or v0 > 373):
                return self.over(i, None)                        # only promising ones drive on to the finish
        self.last = (self.p, t, v)
        a = self.act[self.k] if self.k < len(self.act) and (self.gate is None or self.chain is None) else None
        if a is None:
            prev = (([NONE] * N_PREV) + list(self.used))[-N_PREV:]
            a = int(self.brain.values(*T.sense(car, self.idx, p, prev)).argmax())
        self.used.append(int(a)); self.k += 1
        if a != self.sent: self.press(i, a); self.sent = a; self.view.keys_now = tuple(map(bool, ACTIONS[a]))

    def top(self): return min((c["score"] for c in self.chains), default=1e9)

    def on_checkpoint_count_changed(self, i, cur, target):
        if self.rewinding or cur != target: return
        ms = i.get_simulation_state().race_time if self.mode == "drive" else None
        self.rewind(i, self.home); self.finish(ms); self.mode = "next"      # leave before the finish screen

    def over(self, i, ms):
        self.finish(ms)
        if self.stop or self.todo: self.mode = "next"; return
        self.next(i)

    def finish(self, ms):
        if self.mode != "drive": return
        self.mode = "next"
        if self.chain is None:
            ok = ms == self.src[2] or self.src[2] is None
            print("source", self.src[0], ms, "replays" if ok else f"DIFFERENT: {ms}", "| at 950 m:", None if self.gate is None else (round(self.gate[0]), round(self.gate[1], 1)), flush=True)
            if self.gate:
                self.chains.append(dict(name=self.src[0], score=self.score, act=self.used, rec=self.rec, gate=self.gate, best=self.score, wild=self.src[0].startswith("seed")))
        else:
            self.tries += 1; c = self.chain
            if ms:
                e = dict(train_s=round(self.view.train_s, 1), ms=int(ms)); e["try"] = self.view.tried + self.tries
                self.out.append(e); self.view.finishes.append(dict(e, brain="brute force")); self.view.best_ms = min(self.view.best_ms, int(ms))
            if self.gate is None: return
            self.tops.append(self.gate[1])
            if self.gate[1] > max(371.0, self.fast + .3):        # through the old wall: keep it whatever its time is
                self.fast = self.gate[1]; np.save(OUT / f"fast_{self.fast:05.1f}kmh_{time.strftime('%m%d_%H%M%S')}.npy", np.array(self.used, np.uint8))
                print(time.strftime("%H:%M:%S"), f"FASTER OFF THE HILL: {self.fast:.1f} km/h, from {c['name']}, finish {ms}", flush=True)
            if self.score < c["score"] + self.rng.exponential(1.5):          # a little slack, so it can leave a dead end
                old = {k: x for k, x in c["rec"].items() if k < self.k0}
                c.update(score=self.score, act=self.used, rec={**old, **self.rec}, gate=self.gate); c["best"] = min(c["best"], self.score)
        if ms and (self.best_ms is None or ms < self.best_ms):
            self.best_ms = ms; OUT.mkdir(exist_ok=True); np.save(OUT / f"{ms / 1000:06.2f}s_{time.strftime('%m%d_%H%M%S')}.npy", np.array(self.used, np.uint8))
            print(time.strftime("%H:%M:%S"), f"try {self.tries}: {ms / 1000:.2f} | at 950 m {self.gate[0]:.0f} ms, {self.gate[1]:.1f} km/h", flush=True)

    def next(self, i):
        r, C = self.rng, self.chains
        s = np.array([c["score"] for c in C]); w = np.exp(-(s - s.min()) / 25) + .03
        wild = [c for c in C if c["wild"]]
        if wild and r.random() < .6:                             # seeds: the least tried first, each climbs on its own
            c = wild[int(r.integers(len(wild)))]
        else:
            tame = [n for n, c in enumerate(C) if not c["wild"]]; c = C[r.choice(tame, p=w[tame] / w[tame].sum())]
        act = list(c["act"]); big = r.random() < (.5 if c["wild"] else .25)
        ks = [k for k, x in c["rec"].items() if A <= x["p"] <= Z and k < len(act)]
        first = len(act)
        for _ in range(int(r.choice([1, 2, 3, 5], p=[.2, .3, .3, .2] if big else [.5, .3, .2, 0]))):
            k, n = int(r.choice(ks)), int(np.ceil(r.exponential(6 if big else 3))); kind = r.random()
            if kind < .55: a = int(r.integers(12)); act[k:k + n] = [a] * len(act[k:k + n])       # hold something else for a moment
            elif kind < .75: act[k:k + n] = [act[k - 1]] * len(act[k:k + n])                        # hold the key before it for longer
            elif kind < .87: del act[k]; act.insert(min(k + 3 * n, len(act)), NONE - 3)             # everything a bit earlier
            else: act.insert(k, act[k])                                                          # everything a bit later
            first = min(first, k)
        k = max(x for x in c["rec"] if x <= first); self.k0 = k
        self.begin(i, c["rec"][k], k, act, c)


class View(Actor):
    """Only holds the numbers the panel and graph show."""
    def _writer(self): pass


def main(mins, cls=None, place=OUT, label="Brute force on the hill"):
    place.mkdir(exist_ok=True); v = View(None, NS(seen=NS(value=1), get=lambda x: (None, x)), D); v.tried = 0; v.est = 1e9
    f = OUT / "tries.txt"; v.tried = int(f.read_text()) if f.exists() else 0; v.mode = "brute"
    names = [*sorted(OUT.glob("0*.npy"))[:3], *sorted((D / "replays").glob("*.npy"))[:6]]
    src = [(x.name, np.load(x), round(float(x.name[:6]) * 1000)) for x in names]
    if (place / "chains.npz").exists():
        z = np.load(place / "chains.npz"); src = src[:1] + [(n if n[0] in "scn" else f"chain {n}", z[n], None) for n in z.files]
    if (OUT / "seeds.npz").exists() and not any(x[0].startswith("seed") for x in src):
        z = np.load(OUT / "seeds.npz"); src += [(f"seed {n}", z[n], None) for n in z.files]
    b = (cls or Brute)(src, view=v)
    root = tk.Tk(); ControlPanel(root, v); FinishGraph(root, v)
    k = TMInterface(game_slot()); k.register(b); t0 = time.time(); w = dict(said=t0, last=-1, n=0)

    def save():
        with open(OUT / "finishes.jsonl", "a") as o:
            while w["n"] < len(b.out): o.write(json.dumps(b.out[w["n"]]) + "\n"); w["n"] += 1
        f.write_text(str(v.tried + b.tries))
        if b.chains and not b.todo:                              # where the search is, so a pause loses nothing
            np.savez(place / "chains.npz", **{f"{'nose' if c.get('nose') else 'seed' if c['wild'] else 'chain'} {n}": np.array(c["act"], np.uint8) for n, c in enumerate(b.chains)})

    def tick():
        now = time.time(); v.extra = v.tried + b.tries; v.status = f"{label}: {v.extra:,} tries" + (f"  |  Best landing would finish in {v.est / 1000:.2f} (estimate)" if v.est < 1e8 else "")
        if now - w["said"] > 60:
            w["said"] = now; save()
            print(time.strftime("%H:%M:%S"), f"{b.tries} tries, {b.past} got past the hill | best {b.best_ms} | fastest after hill {np.sort(b.tops)[-3:].round(1)} | chains", [(round(c['gate'][0]), round(c['gate'][1], 1)) for c in sorted(b.chains, key=lambda c: c['wild'])], flush=True)
            if hasattr(b, "say"): b.say()
            if b.steps == w["last"]: print("No contact with the game", flush=True); return close()
            w["last"] = b.steps
        if now - t0 > mins * 60 and now - getattr(b, "gain", 0) > 600 or getattr(v, "found", False): return close()
        root.after(200, tick)

    def close():
        b.stop = True; t = time.time()
        while not b.idle and time.time() - t < 10: root.update(); time.sleep(.02)
        release(k); save(); hasattr(b, "say") and b.say(); print("Saved and stopped" if b.idle else "NOT PARKED\nSaved and stopped", flush=True); os._exit(0)
    root.protocol("WM_DELETE_WINDOW", close); tick(); root.mainloop()


if __name__ == "__main__":
    sys.setswitchinterval(.0005); main(float(sys.argv[1]))
