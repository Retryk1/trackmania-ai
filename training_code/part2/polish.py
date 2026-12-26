"""Brute force on the AI's own stitched lap: small key changes anywhere on it, keeps what crosses the line earlier, measured finer than
the game's 0.01 s. Keys can change every 0.01 s (until 2026-12-24 00:10 every 0.05 s, like the AI drives: that ran dry at 18.24). Never uses the record's keys or line.
Starts from the practice lap and the AI's practice runs that tied it. New bests are replayed from the start line before they count.
Training must be stopped.   python -u polish.py MINUTES [TARGET_MS]"""
import json, shutil, sys, time
import numpy as np
import brute
from brute import Brute, D, NONE
from car import Car
from config import CFG
CFG["decide_ms"] = 10; S = 5                                   # a key per 0.01 s; the car is looked at every S keys
P = D / "polish"; TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 18220
HILL, GATE = 600, 900; KMH = 8.0                              # 1 km/h more at 900 m is worth about 8 ms at the finish
POOL = []                                            # other good laps to borrow stretches from


def sources(n=50):
    demo = np.load(D / "clip/found.npy"); now = int((D / "clip/found_ms.txt").read_text()); out = [("practice lap", demo, now)]
    t = (D / "clip/found.npy").stat().st_mtime
    R = {e["run"]: e for e in map(json.loads, open(D / "runs.jsonl")) if e["ms"] and e["ms"] <= now and e["start_m"] > 0 and e["wall"] > t + 60}; ties = []
    for f in sorted((D / "paths").glob("*.npz")):
        if f.stat().st_mtime < t: continue
        z = np.load(f); a = 0
        for r, m in zip(z["run"], z["n"]):
            act = z["act"][a:a + m]; a += m
            if int(r) in R:
                e = R[int(r)]; k = e["ms"] // 50 + 1 - m; ties.append((e["start_m"], int(r), e["ms"], np.concatenate([demo[:S * k], np.repeat(act, S)])))
    ties.sort(key=lambda x: x[0]); seen = set(); u = []
    for m, r, ms, a in ties:                                     # the earlier it took over, the more it can differ
        if a.tobytes() not in seen: seen.add(a.tobytes()); u.append((f"run {r} from {m} m", a, ms))
    POOL.extend(a for _, a, _ in u)
    if (P / "chains.npz").exists() and (P / "chains.npz").stat().st_mtime > t:
        z = np.load(P / "chains.npz"); out += [(f"chain {x}", z[x] if len(z[x]) > 900 else np.repeat(z[x], S), None) for x in z.files]
    if (P / "landings.npz").exists():
        z = np.load(P / "landings.npz"); out += [(f"landing {x}", z[x], None) for x in z.files]
    print(len(ties), "ties,", len(u), "different", flush=True); return out + u[:n]


class Polish(Brute):
    def __init__(self, src, view=None):
        P.mkdir(exist_ok=True); super().__init__(sources(), view=view); self.ref = None; self.best = 1e9; self.kinds = {}; self.kept = 0; self.cut = 0; self.real = 10**9
        import torch; from net import Net, flat                  # the AI's newest brain, to drive on after a change
        n = Net(); n.load_state_dict(torch.load(D / "latest.pt", map_location="cpu", weights_only=False)["net"]); self.brain.load(flat(n))
        self.starts = []; self.walkers = []; self.dead = []; self.kind = ""; self.free = self.hill = False; self.last_k = 0; self.hills = 0; self.est0 = None; self.walk = None; self.gain = 0

    def on_run_step(self, i, t):
        try: super().on_run_step(i, t)
        except Exception:
            import traceback; traceback.print_exc(); self.mode, self.stop = "new", True

    def begin(self, i, s, k, act, chain):
        self.k0 = k; self.ge = None; self.prev_p = None
        if chain is None: self.free = self.hill = False
        super().begin(i, s, k, act, chain)

    def key(self, i, a):
        self.used.append(a); self.k += 1
        if a != self.sent: self.press(i, a); self.sent = a; self.view.keys_now = tuple(map(bool, brute.ACTIONS[a]))

    def decide(self, i, t, state=None):
        if self.k % S: return self.key(i, self.used[-1] if self.free and self.k // S * S > self.last_k else int(self.act[min(self.k, len(self.act) - 1)]))
        state = state or i.get_simulation_state(); car = Car(state.data); T = self.T; k = self.k
        self.idx, p = T.locate(car.pos, self.idx); self.p = max(self.p, min(p, self.p + 8))
        off = car.pos - T.line[self.idx]; v = float(np.linalg.norm(car.vel_w))
        if np.hypot(off[0], off[2]) > CFG["off_m"] or car.pos[1] < T.floor[self.idx] - 5 or t > 20000 or (self.p > 560 and v * 3.6 < 200): return self.over(i, None)
        c = self.chain
        if c and k > self.last_k + 16 * S and k in c["rec"] and (c["rec"][k]["p"] - self.p) / max(v, 1) > (.09 if self.free else .05): self.cut += 1; return self.over(i, None)
        self.rec[k] = dict(state=state, t=t, idx=self.idx, p=self.p)
        if self.ge is None and self.p >= GATE:
            if self.prev_p and self.prev_p[0] < GATE:
                p0, t0, v0 = self.prev_p; f = (GATE - p0) / max(self.p - p0, 1e-6); self.ge = t0 + f * (t - t0) - KMH * 3.6 * (v0 + f * (v - v0))
                if c is None and self.est0 is None: self.est0 = self.ge
                if car.touch.mean() >= .5 and (c is None or c["rec"][self.k0]["p"] < GATE - 20): self.landed(k)
            else: self.ge = 1e9
            if self.hill: self.hills += 1; return self.over(i, None)
        self.prev_p = (self.p, t, v)
        if self.free and k > self.last_k: a = int(self.brain.values(*T.sense(car, self.idx, p, (([NONE] * brute.N_PREV) + self.used[::-1][::S][:brute.N_PREV][::-1])[-brute.N_PREV:])).argmax())
        else: a = int(self.act[min(k, len(self.act) - 1)])
        self.key(i, a)

    def landed(self, k):
        """a landing good enough to look for the best way home from it"""
        S = self.starts; W = self.walk
        if W is not None and self.ge < W["est"] + self.rng.exponential(1.2):     # a walker may get a little worse, to find its way to another line
            c = self.chain; W.update(est=self.ge, act=list(self.used) + list(c["act"][k:]), rec={**{q: x for q, x in c["rec"].items() if q < self.k0}, **self.rec})
        far = lambda a, b: sum(x != y for x, y in zip(a[:k], b[:k])) > 4
        if any(not far(self.used, a) for a in self.dead): return          # nearly the same as one that never got home fast
        near = [x for x in S if not far(self.used, x["act"])]
        if near:                                                 # nearly the same as one we have: only the better one stays
            if self.ge >= min(x["est"] for x in near) - .02: return
            S[:] = [x for x in S if not any(x is y for y in near)]
        if len(S) >= 12:
            w = max(S, key=lambda x: x["est"])
            if self.ge >= w["est"]: return
            S.remove(w)
        c = self.chain or {"rec": {}, "act": self.act}
        if self.ge < min((x["est"] for x in S), default=1e9) - .5: self.gain = time.time(); print(time.strftime("%H:%M:%S"), f"try {self.tries} BEST LANDING: {self.ge - self.est0:+.1f} ms compared to the practice lap", flush=True)
        S.append(dict(name=f"landing {self.ge - self.est0:+.1f}", est=self.ge, score=1e9, n=0, k=k, act=list(self.used) + list(c["act"][k:]), rec={**{q: x for q, x in c["rec"].items() if q < self.k0}, **self.rec}, gate=(0, 0.0), wild=False))

    def on_checkpoint_count_changed(self, i, cur, target):
        if self.rewinding or cur != target or self.mode != "drive": return super().on_checkpoint_count_changed(i, cur, target)
        s = i.get_simulation_state(); car = Car(s.data); ms = s.race_time
        if self.ref is None: v = car.vel_w / np.linalg.norm(car.vel_w); self.ref = (car.pos.copy(), v, float(np.dot(car.vel_w, v)))
        x, d, _ = self.ref; self.fine = ms - 1000 * float(np.dot(car.pos - x, d)) / max(float(np.dot(car.vel_w, d)), 1)
        super().on_checkpoint_count_changed(i, cur, target)

    def finish(self, ms):
        if self.mode != "drive": return
        self.mode = "next"; stamp = time.strftime("%H:%M:%S")
        if self.chain is None:
            n, act, want = self.src; ok = ms is not None and (want is None or ms == want)
            print(stamp, n, ms, "replays" if ok else f"DIFFERENT (expected {want})", f"| fine {self.fine:.1f}" if ms else "", flush=True)
            if ok and n == "check":
                self.real = ms; self.view.best_ms = min(self.view.best_ms, ms); f = P / f"{ms / 1000:06.2f}s_{time.strftime('%m%d_%H%M%S')}.npy"; np.save(f, np.array(self.used, np.uint8))
                print(stamp, f"REAL NEW BEST {ms} saved as {f.name}", flush=True)
                if ms <= TARGET: self.view.found = True
            elif ok:
                if n == "practice lap": self.real = ms
                self.chains.append(dict(name=n, score=self.fine, act=list(self.used), rec=self.rec, gate=(ms, 0.0), wild=False)); self.best = min(self.best, self.fine)
            if not self.todo and self.chains:
                self.chains = sorted(self.chains, key=lambda c: c["score"])[:8]; self.view.est = self.best
            return
        self.tries += 1; c = self.chain; self.kinds.setdefault(self.kind, [0, 0, 0])[0] += 1
        if ms is None: return
        self.past += 1
        e = dict(train_s=round(self.view.train_s, 1), ms=int(ms)); e["try"] = self.view.tried + self.tries; self.out.append(e)
        self.view.finishes.append(dict(e, brain="brute force"))
        if self.fine < c["score"] + self.rng.exponential(.25):
            if self.fine < c["score"] - .01: self.kinds[self.kind][1] += 1
            c.update(score=self.fine, act=list(self.used), rec={**{k: x for k, x in c["rec"].items() if k < self.k0}, **self.rec}, gate=(ms, 0.0)); self.kept += 1
            if "est" in c and self.fine < max(x["score"] for x in self.chains) - .01:       # a new landing has caught up: it joins the good laps
                self.chains.remove(max(self.chains, key=lambda x: x["score"])); self.chains.append({k: v for k, v in c.items() if k not in ("est", "n", "k")} | dict(act=list(c["act"]), rec=dict(c["rec"])))
        if self.fine < self.best - .05:
            if self.fine < self.best - .3: self.gain = time.time()
            self.best = self.view.est = self.fine; self.kinds[self.kind][2] += 1; print(stamp, f"try {self.tries}: {ms}, fine {self.fine:.1f} | {self.kind}, changed at {c['rec'][self.k0]['p']:.0f} m | {c['name']}", flush=True)
            np.save(P / "best.npy", np.array(self.used, np.uint8))
        if ms < self.real and not self.todo: self.real = ms; self.todo.append(("check", list(self.used), ms))

    def next(self, i):
        r, C = self.rng, self.chains
        if self.tries and self.tries % 1500 == 0 and len(C) > 4:                          # the worst one starts again from the best
            w, g = max(C, key=lambda c: c["score"]), min(C, key=lambda c: c["score"]); w.update({k: (dict(x) if k == "rec" else list(x) if k == "act" else x) for k, x in g.items()})
        self.free = self.hill = False; self.walk = None; u = r.random()
        bad = [x for x in self.starts if x["n"] > 700 and x["score"] > self.best + 3 or x["n"] > 200 and x["score"] > self.best + 40]
        for x in bad: self.dead = self.dead[-39:] + [list(x["act"][:x["k"]])]
        self.starts = [x for x in self.starts if not any(x is y for y in bad)]
        if not self.walkers and C:
            self.walkers = [dict(name="walker", est=c.get("est", self.est0 + 5), act=list(c["act"]), rec=dict(c["rec"])) for c in (sorted(self.starts, key=lambda x: x["est"])[:3] + C * 5)[:5]]
        if self.walkers and u < .2:                              # five searches of the hill that each go their own way
            W = self.walkers[int(r.integers(len(self.walkers)))]
            if r.random() < .001 or W["est"] > self.est0 + 12: c = C[int(r.integers(len(C)))]; W.update(est=self.est0 + 5, act=list(c["act"]), rec=dict(c["rec"]))
            self.walk = W; return self.change(i, W, "hill", HILL, GATE - 30)
        if self.starts and u < .7:
            S = sorted(self.starts, key=lambda x: x["est"]); c = S[min(int(r.exponential(3)), len(S) - 1)]
            if u < .35: return self.change(i, c, "hill", HILL, GATE - 30)
            c["n"] += 1; return self.change(i, c, "home", GATE, 9999)
        if u > .85: return self.change(i, C[int(r.integers(len(C)))], "ai", HILL, 9999)
        s = np.array([c["score"] for c in C]); w = np.exp(-(s - s.min()) / 3) + .05; c = C[r.choice(len(C), p=w / w.sum())]
        act = list(c["act"]); N = len(act); hill = min((k for k, x in c["rec"].items() if x["p"] >= HILL), default=N // 2)
        lo = hill if r.random() < .85 else 2; first, last = N, 0
        if len(C) > 1 and r.random() < .35:                       # a stretch of another good lap
            o = POOL[int(r.integers(len(POOL)))] if POOL and r.random() < .7 else C[int(r.integers(len(C)))]["act"]; k = int(r.integers(lo, N - 25)); n = int(r.integers(10, 300)); act[k:k + n] = o[k:k + n]; self.kind = "mix"
            d = [x for x in range(min(N, len(act))) if act[x] != c["act"][x]]
            if d: first, last = d[0], d[-1]
        if first == N:
            for _ in range(int(r.choice([1, 2, 3], p=[.6, .3, .1]))):
                k = int(r.integers(lo, N - 1)); n = int(np.ceil(r.exponential(12 if r.random() < .4 else 3))); u = r.random()
                if u < .4: a = int(r.integers(12)); act[k:k + n] = [a] * len(act[k:k + n]); self.kind = "hold"
                elif u < .75:                                    # press or let go a moment earlier or later
                    e = [x for x in range(max(lo, 1), N) if act[x] != act[x - 1]]
                    if e:
                        k = e[int(r.integers(len(e)))]; m = int(r.choice([1, 2, 3, 5, 8], p=[.4, .25, .15, .15, .05]))
                        if r.random() < .5: act[k:k + m] = [act[k - 1]] * len(act[k:k + m]); n = m
                        else: k = max(k - m, 1); act[k:k + m] = [act[k + m]] * m; n = m
                    self.kind = "timing"
                elif u < .88: act.insert(min(k + 2 * n, len(act)), NONE); del act[k]; act[min(k + 2 * n - 1, N - 1)] = act[min(k + 2 * n - 2, N - 1)]; n = 2 * n; self.kind = "earlier"
                else: x = min(k + 2 * n, N - 1); act.insert(k, act[k]); del act[x]; n = 2 * n; self.kind = "later"
                first, last = min(first, k), max(last, k + n)
        self.last_k = last; k = max(x for x in c["rec"] if x <= first); self.begin(i, c["rec"][k], k, act, c)

    def change(self, i, c, kind, a, z):
        """hill: other keys on the hill, stops at the landing. home / ai: a small change, then mostly the AI drives on by itself"""
        r = self.rng; act = list(c["act"]); ks = [k for k, x in c["rec"].items() if a <= x["p"] <= z and k < len(act) - 1]; self.kind = kind
        if not ks: ks = [max(k for k in c["rec"] if k < len(act) - 1)]
        first, last = len(act), 0
        for _ in range(int(r.choice([1, 2, 3], p=[.5, .3, .2])) if kind == "hill" else 1):
            k = min(int(r.choice(ks)) + int(r.integers(S)), len(act) - 2); n = int(np.ceil(r.exponential(10 if r.random() < .4 else 3)))
            e = [x for x in range(max(min(ks), 1), min(max(ks) + S, len(act) - 1)) if act[x] != act[x - 1]]
            if e and r.random() < .5: 
                k = int(r.choice(e)); n = int(r.choice([1, 2, 3, 5, 8], p=[.4, .25, .15, .15, .05]))
                if r.random() < .5 or k - n < min(ks): act[k:k + n] = [act[k - 1]] * len(act[k:k + n])       # a key change a bit later
                else: act[k - n:k] = [act[k]] * n; k -= n                                                    # or earlier
            elif r.random() < .85: act[k:k + n] = [int(r.integers(12))] * len(act[k:k + n])
            first, last = min(first, k), max(last, k + n)
        self.hill = kind == "hill"; self.free = kind != "hill" and r.random() < .75; self.last_k = last
        k = max(x for x in c["rec"] if x <= first); self.begin(i, c["rec"][k], k, act, c)

    def say(self):
        if self.todo: return
        near = [w for w in self.walkers if w["est"] < self.est0 - .5]      # kept for the next turn
        np.savez(P / "landings.npz", **{str(n): np.array(c["act"], np.uint8) for n, c in enumerate(sorted([*self.starts, *near], key=lambda x: x["est"])[:14])})
        print("   ", f"walkers {[round(w['est'] - self.est0, 1) for w in self.walkers]}, dropped {len(self.dead)}, landings tried {self.hills}: {[(round(x['est'] - self.est0, 1), x['n'], round(min(x['score'], 99999))) for x in sorted(self.starts, key=lambda x: x['est'])[:6]]} |", f"best fine {self.best:.1f}, real {self.real} | kept {self.kept}, given up early {self.cut} | tried/better/new best: {self.kinds} | {[round(c['score'], 1) for c in self.chains]}", flush=True)


if __name__ == "__main__":
    sys.setswitchinterval(.0005); brute.main(float(sys.argv[1]), Polish, P, "Brute force on the AI's lap")
