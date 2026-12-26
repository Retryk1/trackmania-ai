"""Goes ONLY for the clip at the top of the hill: a front wheel hits the raised border just before the jump, the nose dips,
and the car lands early without slowing down. A slower finish doesn't matter here. Keys can change every 0.01 s.
Each try stops right after the landing (880 m). Judged by the estimated finish: the time there + the AI's best time for the
rest of the track at that speed (section_time.py). Only the best landings drive on to a real finish. Never uses the record's keys or line.
Training must be stopped first.   python clip.py MINUTES"""
import sys, time
import numpy as np
import brute
from brute import Brute, D, NONE
from car import Car
from config import CFG
from track import ACTIONS, N_PREV
OUT = D / "clip"; FOUND = OUT / "found.npy"
SAFE = 30                                                        # ms. The most a run has beaten its estimate by is 16 ms (5,000 finishes):
                                                                 # a landing this close to a new best always drives on to a real finish
SWITCH = 18380                                                   # this time or faster: the clip is found, the AI takes over (go.py)
A, Z, TOP, DOWN, GATE = 560, 752, 780, 870, 880
EARLY = 680                                                      # every try changes something before this: up to here we are as fast as the
                                                                 # record, then our runs lose 10 km/h. Starting later is too late for the clip


class Clip(Brute):
    def __init__(self, src, **k):
        # the fastest finish found here, first: it has to replay from a proper start
        f = sorted((x for x in OUT.glob("fast_*.npy") if x.name.split("_")[2].isdigit()), key=lambda x: int(x.name.split("_")[2]))[:1]
        src = [(x.name, np.load(x), int(x.name.split("_")[2])) for x in f] + src
        # runs with a key per 0.05 s become a key per 0.01 s
        super().__init__([(n, a if len(a) > 900 else np.repeat(a, 5), None if n[0] in "sc" else ms) for n, a, ms in src], **k)
        self.data = []; self.record = -1e9; self.fast = 354.0; self.rest = np.load(OUT / "rest.npy"); self.est = None; self.close = 0; self.pairs = []; self.top_nose = -1e9

    def on_run_step(self, i, t):
        if self.mode != "drive": return super().on_run_step(i, t)
        self.steps += 1; V = self.view; now = time.perf_counter()
        V.train_s += min(now - self.wall, 1.0) if self.wall else 0; self.wall = now
        if V.speed != self.speed: self.speed = V.speed; i.set_speed(self.speed)
        try: self.tick(i, t)
        except Exception:                                        # the game link hides errors: show them and stop cleanly
            import traceback; traceback.print_exc(); self.mode, self.stop = "new", True

    def begin(self, i, s, k, act, chain):
        self.rewind(i, s.get("state", self.home)); i.clear_event_buffer()
        self.t0, self.k, self.idx, self.p, self.act, self.chain = s["t"], k, s["idx"], s["p"], act, chain
        self.rec, self.gate, self.last, self.v780, self.land, self.dip, self.kick, self.air, self.E = {}, None, None, None, None, 0.0, 0.0, False, None
        self.at, self.air_m, self.v870, self.est = None, 0.0, None, None; self.spin = None; self.free = False; self.used = list(act[:k]); self.sent = None; self.mode = "drive"; self.kick_p = 0
        self.tick(i, s["t"], s.get("state", self.home))

    def tick(self, i, t, state=None):
        k = self.k; near = 540 < self.p < 885
        if near or k % 5 == 0:
            state = state or i.get_simulation_state(); car = Car(state.data); T = self.T
            self.idx, p = T.locate(car.pos, self.idx); self.p = max(self.p, min(p, self.p + 8)); p0 = self.p
            v = float(np.linalg.norm(car.vel_w)) * 3.6; off = car.pos - T.line[self.idx]
            if np.hypot(off[0], off[2]) > CFG["off_m"] or car.pos[1] < T.floor[self.idx] - 5 or t > 25000 or (p0 > 580 and v < 270): return self.over(i, None)
            if near:
                if 640 < p0 < 770 and self.spin is not None:
                    d = float(np.abs(car.spin - self.spin)[[0, 2]].max())        # a jolt in pitch or roll within 0.01 s
                    if d > self.kick: self.kick, self.kick_p = d, p0
                self.spin = car.spin.copy()
                if p0 > 740 and not car.touch.any(): self.air = True
                if self.v780 is None and p0 >= TOP: self.v780, self.dip, self.high = v, float(car.rot[1, 2]), float(car.pos[1])       # nose up/down there
                if TOP <= p0 <= DOWN and self.at is not None: self.air_m += (p0 - max(self.at, TOP)) * (1 - car.touch.mean())
                self.at = p0
                if self.v870 is None and p0 >= DOWN:
                    self.v870 = v
                    if self.chain is not None and self.chain.get("nose") and self.nosed(i): return
            if k % 5 == 0 and A - 40 < p0 < Z: self.rec[k] = dict(state=state, t=t, idx=self.idx, p=p0)
            if self.gate is None and p0 >= GATE:
                a, b, c = self.last; f = (GATE - a) / (p0 - a); self.gate = (b + f * (t - b), c + f * (v - c)); self.past += 1
                if self.v870 is not None and self.v780 is not None:
                    self.land = self.air_m; self.raw = float(self.gate[0] + np.polyval(self.rest, self.gate[1])); self.est = self.raw + (0 if car.touch.mean() >= .5 else 60)      # still flying: not landed
                    self.E = (18600 - self.est) / 10; self.view.est = min(self.view.est, self.est) if self.chain else self.view.est
                    if self.judge(i): return
            self.last = (p0, t, v)
        own = k < len(self.act) and (self.chain is None or self.p < 790)     # from the landing on, the AI drives
        if own: a = int(self.act[k])
        elif k % 5 == 0 or not self.free:
            u = self.used[::-1][::5][:N_PREV][::-1]; prev = ([NONE] * N_PREV + u)[-N_PREV:]
            if not (near or k % 5 == 0): car = Car(i.get_simulation_state().data); self.idx, p = self.T.locate(car.pos, self.idx)
            a = int(self.brain.values(*self.T.sense(car, self.idx, p, prev)).argmax()); self.free = True
        else: a = self.used[-1]
        self.used.append(a); self.k += 1
        if a != self.sent: self.press(i, a); self.sent = a; self.view.keys_now = tuple(map(bool, ACTIONS[a]))

    @staticmethod
    def want(v, dip, high):
        """fast, low and nose down at 780 m. 1 metre lower is worth 6 km/h: that is what our slow and fast runs trade."""
        return v + 25 * min(max(-dip, -.3), .25) - 6 * (high - 42)

    def nosed(self, i):
        """Chains that only want the clip itself: fast over the top with the nose tipped down."""
        c = self.chain; F = self.want(self.v780, self.dip, self.high)
        if F <= c["score"] - self.rng.exponential(.3): return False       # not kept here, but its landing is still judged
        better = F > self.top_nose + .5
        c.update(score=F, act=self.used + self.act[len(self.used):], rec={**{k: x for k, x in c["rec"].items() if k < self.k0}, **self.rec}, info=(F, self.v780, self.v870, self.air_m, self.dip, self.kick, self.kick_p, self.high))
        if better:
            self.top_nose = F
            print(time.strftime("%H:%M:%S"), f"FAST+LOW+NOSE DOWN try {self.tries}: {F:.1f} | {self.v780:.1f} km/h at 780 m, nose {self.dip:+.2f}, height {self.high:.1f} m, jolt {self.kick:.2f} at {self.kick_p:.0f} m, {self.v870:.1f} at 870 m | from {c['name']}", flush=True)
        return False                                             # drives on, to see what it is worth after the hill

    def judge(self, i):
        self.good = self.chain is None or self.E > self.record + .2
        if self.chain is None: return False
        c = self.chain
        if c.get("nose"):                                        # a good one joins the runs that go for speed after the hill
            pool = [x for x in self.chains if not x.get("nose")]; worst = min(pool, key=lambda x: x["score"])
            if self.E > worst["score"] + .5: worst.update(score=self.E, act=list(self.used), rec=dict(c["rec"]), name="from " + c["name"], info=c["info"])
        self.data.append((self.E, self.v780, self.v870, self.land, self.dip, self.kick, self.kick_p, self.high))
        if not c.get("nose") and self.E > c["score"] - self.rng.exponential(.4):
            c.update(score=self.E, act=self.used + self.act[len(self.used):], rec={**{k: x for k, x in c["rec"].items() if k < self.k0}, **self.rec}, info=self.data[-1])
        if self.good:
            self.record = self.E
            np.save(OUT / f"section_{self.est / 1000:06.3f}_{time.strftime('%m%d_%H%M%S')}.npy", np.array(self.used, np.uint8))
            print(time.strftime("%H:%M:%S"), f"BEST LANDING try {self.tries}: would finish in {self.est / 1000:.3f} | {self.v780:.1f} km/h at 780 m, {self.gate[1]:.1f} at 880 m, wheels in the air for {self.land:.0f} m, nose {self.dip:+.2f}, jolt {self.kick:.2f} at {self.kick_p:.0f} m | from {c['name']}", flush=True)
            return False
        if self.raw < self.view.best_ms - 10 + SAFE: self.close += 1; return False
        if self.rng.random() < .01: return False      # a few drive on anyway, to see what the landing is worth
        self.over(i, None); return True

    def finish(self, ms):
        if self.mode != "drive": return
        self.mode = "next"; g = self.gate
        if self.chain is None:
            print("source", self.src[0], ms, "replays" if self.src[2] in (None, ms) else "DIFFERENT", "| landing", None if self.E is None else (round(self.E, 1), round(self.v780, 1), round(self.v870, 1), round(self.land), round(self.dip, 2), round(self.kick, 2), round(self.kick_p)), "| 880 m", g and (round(g[0]), round(g[1], 1)), "| estimated finish", self.est and round(self.est), flush=True)
            if self.src[0] == "check":
                print(time.strftime("%H:%M:%S"), f"{self.src[2]} replays from a proper start:", ms == self.src[2], flush=True)
                if ms == self.src[2]: np.save(FOUND, np.array(self.used, np.uint8)); self.view.found = True
                return
            if self.E is not None:
                self.record = max(self.record, self.E); self.view.est = min(self.view.est, self.est)
                nose = self.src[0].startswith("nose")             # the fast, low, nose-down hunt carries on where it was
                self.chains.append(dict(nose=nose, name=self.src[0], score=self.want(self.v780, self.dip, self.high) if nose else self.E, act=self.used, rec=self.rec, gate=g or (0, 0), wild=self.src[0].startswith("seed"), info=(self.E, self.v780, self.v870, self.land, self.dip, self.kick, self.kick_p, self.high)))
            return
        self.tries += 1
        if ms and self.est: self.pairs.append((self.raw, ms))
        if ms:
            e = dict(train_s=round(self.view.train_s, 1), ms=int(ms)); e["try"] = self.view.tried + self.tries
            self.out.append(e); self.view.finishes.append(dict(e, brain="brute force")); self.view.best_ms = min(self.view.best_ms, int(ms))
            if ms <= SWITCH and not self.todo: self.todo.append(("check", list(self.used), ms))
        if g:
            self.tops.append(g[1])
            if g[1] > self.fast + .3 or (ms and ms < (self.best_ms or 18470)):
                self.fast = max(self.fast, g[1]); self.best_ms = min(self.best_ms or 10**9, ms or 10**9)
                np.save(OUT / f"fast_{g[1]:05.1f}kmh_{ms}_{time.strftime('%m%d_%H%M%S')}.npy", np.array(self.used, np.uint8))
                print(time.strftime("%H:%M:%S"), f"FASTER OFF THE HILL: {g[1]:.1f} km/h at 880 m, {g[0]:.0f} ms, finish {ms}, estimated {self.est:.0f}", flush=True)

    def next(self, i):
        r = self.rng
        if not any(c.get("nose") for c in self.chains):          # a copy of every run, for the nose-down hunt
            for c in list(self.chains):
                _, v, v2, air, dip, *_, high = c["info"]; self.chains.append(dict(c, rec=dict(c["rec"]), nose=True, score=self.want(v, dip, high)))
        nose = r.random() < .5; C = [c for c in self.chains if bool(c.get("nose")) == nose]; s = np.array([c["score"] for c in C]); w = np.exp((s - s.max()) / 4) + .05
        c = C[r.choice(len(C), p=w / w.sum())]; act = list(c["act"])
        ks = [k for k, x in c["rec"].items() if x["p"] >= A]; lo, hi = min(ks), max(ks) + 5; first = len(act)
        cut = max([k for k in ks if c["rec"][k]["p"] <= EARLY], default=lo) + 1
        for n_th in range(int(r.choice([1, 2, 3, 4], p=[.35, .3, .2, .15]))):
            k, n = int(r.integers(lo, hi if n_th else cut)), int(np.ceil(r.exponential(r.choice([2, 6, 20])))); x = r.random()
            if x < .6: act[k:k + n] = [int(r.choice([0, 1, 2, 3, 4, 5, 6, 9, 10, 11], p=[.18, .24, .24, .06, .06, .06, .04, .04, .04, .04]))] * len(act[k:k + n])
            elif x < .8: act[k:k + n] = [act[k - 1]] * len(act[k:k + n])
            elif x < .9: del act[k:k + n]; act[hi:hi] = [0] * n
            else: act[k:k] = [act[k]] * n; del act[hi:hi + n]
            first = min(first, k)
        k = max(x for x in c["rec"] if x <= first); self.k0 = k
        self.begin(i, c["rec"][k], k, act, c)

    def say(self):
        a = np.array(self.data[-6000:])
        if len(a) > 50:
            print("   landings: typical", np.median(a, 0).round(2), "| jolts 50/90/99/max", np.percentile(a[:, 5], (50, 90, 99, 100)).round(2), "| best chains", [tuple(np.round(c["info"], 1).tolist()) for c in sorted(C, key=lambda c: -c["score"])[:3]] if (C := self.chains) else "", flush=True)
            np.save(OUT / "landings.npy", np.array(self.data))
        if self.pairs:
            q = np.array(self.pairs); print(f"   estimates: {self.close} close ones drove on, {len(q)} real finishes, fastest compared with its estimate {(q[:, 1] - q[:, 0]).min():+.0f} ms, typical {np.median(q[:, 1] - q[:, 0]):+.0f} ms", flush=True); np.save(OUT / "estimates.npy", q)


if __name__ == "__main__":
    sys.setswitchinterval(.0005); OUT.mkdir(exist_ok=True); brute.main(float(sys.argv[1]), Clip, OUT, "Going for the clip")
