"""The driving half: plays Trackmania through TMInterface, one run after another."""
import json
import queue as q
import threading
import time
from collections import defaultdict, deque

import numpy as np
from tminterface.client import Client

from car import Car
from config import CFG, at
from net import Driver
from track import ACTIONS, KEYS, N_PREV, Track

FINISH, TIMEOUT, STUCK, OFF = 0, 1, 2, 3
ENDS = ("finished", "out of time", "stuck", "off the track")
IDEAS = dict(edge="ride the edge", gas="let off the gas", crazy="crazy moves")   # viewers' ideas, as named on the graph
METHODS = ("guess", "normal", "edge", "crazy")          # "gas" turned off 2026-12-23: 0 of 1,569 laps at 18.46 or better
NONE = 3                                                         # action number of "no keys"


class Actor(Client):
    def __init__(self, send, box, folder, track=None, seed=None, speed=None):
        super().__init__()
        self.send, self.box, self.folder = send, box, folder
        self.track, self.rng = track or Track(), np.random.default_rng(seed)
        self.brain, self.version, self.speed = Driver(), -1, speed or CFG["speed"]
        # used by the control panel (same names as Part 1)
        self.paused = self.watch_request = self.save_request = self.watching = self.flat_alert = False
        self.keys_now, self.status, self.applied_speed = (False,) * 4, "Waiting for the game...", None
        self.train_s, self.best_progress, self.n, self.finishes = 0.0, 0, len(self.track.line), []
        self.restarts = self.reconnects = 0
        self.last_wall, self.best_act = None, None
        self.connected, self.stop, self.idle, self.rewinding = False, False, False, False
        self.mode, self.steps, self.runs = "restart", 0, 0
        self.method = None
        self.check, self.checking = None, False                  # a new best waiting to be replayed / being replayed
        self.home = None                                         # the car on the start line at 0.00
        self.starts = defaultdict(lambda: deque(maxlen=CFG["per_bin"]))   # practice starts, by 25 m of track
        self.splits = defaultdict(list)                          # the best passes at each point: (score, number, start)
        f = folder / "clip" / "found.npy"                        # a run with the clip, found by clip.py (a key per 0.01 s)
        self.demo, self.clip_starts = np.load(f) if f.exists() else None, []
        self.turn, self.practice_turn = 0, 0                     # whose turn it is among the five methods
        self.best_ms, self.best_guess = None, None
        self.clips, self.slow = 0, deque(maxlen=20000)
        self.evals = deque(maxlen=200)
        self._continue_counts()
        self.disk = q.Queue()
        threading.Thread(target=self._writer, daemon=True).start()

    # ---------- files (never written inside the game's callback) ----------
    def _continue_counts(self):
        f, ok = self.folder / "runs.jsonl", self.folder / "confirmed.txt"
        ok = set(map(int, ok.read_text().split())) if ok.exists() else set()
        for l in f.read_text().splitlines() if f.exists() else []:
            e = json.loads(l)
            self.runs, self.train_s = e["run"] + 1, e["train_s"]
            self.best_progress = max(self.best_progress, e["m"] if e["start_m"] == 0 else 0)
            if e["ms"] and e["start_m"] == 0 and (not e.get("check") or e["run"] in ok):
                self._count_finish(e)
        b = self.folder / "brute" / "finishes.jsonl"             # what brute.py found, for the graph and the best time
        for l in b.read_text().splitlines() if b.exists() else []:
            e = json.loads(l)
            if e["ms"] < (self.best_ms or 1e9):
                self.best_ms, self.last_gain_s = e["ms"], e["train_s"]
            self.finishes.append(dict(e, brain="brute force")); self.train_s = max(self.train_s, e["train_s"])
        b = self.folder / "joined" / "finishes.jsonl"            # the AI's own keys from several tries, replayed from the start line (join.py)
        for l in b.read_text().splitlines() if b.exists() else []:
            e = json.loads(l)
            if e["ms"] < (self.best_ms or 1e9): self.best_ms, self.last_gain_s = e["ms"], e["train_s"]
            self.finishes.append(dict(e, brain="brute force" if e.get("mixed") else "stitched laps"))
        b = self.folder / "brute" / "tries.txt"; self.extra = int(b.read_text()) if b.exists() else 0
        b = self.folder / "status.json"                          # runs that were driven but missed the log still count as attempts
        try: x = json.loads(b.read_text()); self.runs = max(self.runs, x["attempts"] - self.extra); self.train_s = max(self.train_s, x["train_s"])
        except (OSError, ValueError, KeyError): pass
        self.finishes.sort(key=lambda f: f["train_s"])
        best = sorted([*(self.folder / "replays").glob("*.npy"), *(self.folder / "brute").glob("0*.npy")], key=lambda f: f.name)
        self.best_act = np.load(best[0]) if best else None

    def _count_finish(self, e):
        self.finishes.append(dict(train_s=e["train_s"], ms=e["ms"], gen=e["run"] // 100 + 1, car=e["run"] % 100,
                                  brain="best guess" if e["guess"] else IDEAS.get(e.get("idea"), "trying things")))
        if e["ms"] < (self.best_ms or 1e9):
            self.last_gain_s = e["train_s"]
        self.best_ms = min(self.best_ms or 1e9, e["ms"])
        if e["guess"]:
            self.best_guess = min(self.best_guess or 1e9, e["ms"])

    last_gain_s = 0.0
    gen = property(lambda self: self.runs // 100 + 1)
    car_i = property(lambda self: self.runs % 100)
    extra = 0                                                    # brute force tries, part of the total number of attempts
    attempts = property(lambda self: self.runs + self.extra)
    best_time = property(lambda self: self.best_ms)
    group_size = 100

    def _writer(self):
        """Every attempt is kept: keys, path, result. 200 runs per file."""
        (self.folder / "paths").mkdir(parents=True, exist_ok=True)
        (self.folder / "replays").mkdir(exist_ok=True)
        (self.folder / "brains").mkdir(exist_ok=True)
        pack = []
        while True:
            e = self.disk.get()
            if e is not None:
                if callable(e):
                    self._keep(e); self.disk.task_done(); continue
                info, act, path, brain = e
                self._keep(lambda: self._log(info))
                if info["ms"] and info["start_m"] == 0:
                    self._keep(lambda: self._replay(info, act))
                if brain is not None:
                    self._keep(lambda: np.save(self.folder / "brains" / f"{info['ms'] / 1000:06.2f}s_run{info['run']:07d}.npy", brain))
                pack.append((info["run"], act, path))
            if pack and (e is None or len(pack) == 200):
                self._keep(lambda: np.savez_compressed(self.folder / "paths" / f"{pack[0][0]:07d}.npz", run=[p[0] for p in pack],
                                    n=[len(p[1]) for p in pack], act=np.concatenate([p[1] for p in pack]),
                                    path=np.concatenate([p[2] for p in pack])))
                pack = []
            self.disk.task_done()

    def _log(self, info):
        with open(self.folder / "runs.jsonl", "a") as o:
            o.write(json.dumps(info) + "\n")

    def _keep(self, write):
        """A file that is locked for a moment must not stop the saving: try again for up to 30 s, and never give up on the next one."""
        for n in range(60):
            try: return write()
            except OSError as x:
                if n == 59: print(time.strftime("%H:%M"), "Problem: could not save a file:", x, flush=True)
                time.sleep(0.5)
            except Exception as x:
                return print(time.strftime("%H:%M"), "Problem while saving:", repr(x), flush=True)

    def _replay(self, info, act):
        """A TMInterface input file, so the game can play this run back."""
        lines, held = [], [False] * 4
        for i, a in enumerate([*act, NONE]):
            for k, name in enumerate(("up", "down", "left", "right")):
                if ACTIONS[a][k] != held[k]:
                    held[k] = ACTIONS[a][k]
                    lines.append(f"{i * CFG['decide_ms'] + 10} {'press' if held[k] else 'rel'} {name}")
        name = f"{info['ms'] / 1000:06.2f}s_run{info['run']:07d}{'_guess' if info['guess'] else ''}.txt"
        out = self.folder / ("replays_unconfirmed" if info.get("check") else "replays")
        out.mkdir(exist_ok=True)
        if info.get("check") or info["ms"] <= (self.best_ms or 1e9):
            np.save(out / name.replace(".txt", ".npy"), act)
        (out / name).write_text("\n".join(lines) + "\n")

    def _true_run(self, info, states, step_ms, ok):
        """What the car really did in a new best: the game's own full state at every step."""
        (self.folder / "true_runs").mkdir(exist_ok=True)
        np.savez_compressed(self.folder / "true_runs" / f"{info['ms'] / 1000:06.2f}s_run{info['run']:07d}_{'confirmed' if ok else 'as_driven'}.npz",
                            states=np.frombuffer(b"".join(states), np.uint8).reshape(len(states), -1), step_ms=step_ms)

    def flush(self):
        self.disk.put(None)
        self.disk.join()

    # ---------- the game calls these ----------
    def on_registered(self, iface):
        self.connected = True

    def on_deregistered(self, iface):
        self.connected = False

    def on_run_step(self, iface, t):
        self.connected = True
        self.steps += 1
        if self.steps == 1:
            self.applied_speed = None
            for c in ("set autorewind false", "set autorewind_nofinish false"):   # each run left a 260 KB snapshot in the game
                iface.execute_command(c)
            return self._start(iface)
        now = time.perf_counter()
        if self.mode == "drive" and not self.watching and self.last_wall is not None:
            self.train_s += min(now - self.last_wall, 1.0)
        self.last_wall = now
        if self.mode == "hold":                                  # paused: the car waits on the start line
            if not self.paused:
                self._start(iface)
            return
        if self.mode == "again":
            if t >= 100:
                self._rewind(iface, self.home)
                self._begin(iface, 0, None)
                self._decide(iface, 0, Car(self.home.data))
            return
        if self.mode == "escape":                                # back from the finish line
            return self._start(iface)
        if t < 0:
            if self.mode == "restart":
                self.mode = "countdown"
                self._press(iface, NONE)
            return
        if self.mode == "countdown" and t == 0:
            if self.home is None:
                self.home = iface.get_simulation_state()
            if self.stop or self.paused:
                self._set_speed(iface, 1)
                self.mode, self.idle, self.status = "parked" if self.stop else "hold", self.stop, "Paused"
                return
            # A long run leaves something behind that changes the next one about half the time.
            # Loading the same saved start line every time clears it (96 of 97 runs came out identical).
            if self.demo is not None and not self.clip_starts and not (self.watching or self.checking):
                self._press(iface, int(self.demo[0])); self.mode, self.idx, self.shown = "demo", 0, []
                return
            self._rewind(iface, self.home)
            self._begin(iface, 0, None)
            return self._decide(iface, 0, Car(self.home.data))
        if self.mode == "demo":
            return self._show(iface, t)
        if self.mode == "drive" and self.checking:
            self.true.append(bytes(iface.get_simulation_state().data))
        if self.mode == "drive" and (t - self.t0) % CFG["decide_ms"] == 0:
            if t - self.t0 == 100:                               # a moment after the start, never right at it
                self._set_speed(iface, 1 if self.watching else self.speed)
            t1 = time.perf_counter()
            self._decide(iface, t)
            self.slow.append(time.perf_counter() - t1)

    def _show(self, iface, t):
        """Plays the clip run once and keeps the car at every 0.05 s of it: the AI practises from these."""
        k = t // 10; self.status = "Showing the clip run once"
        if t % CFG["decide_ms"] == 0:
            s = iface.get_simulation_state(); self.idx, p = self.track.locate(Car(s.data).pos, self.idx)
            prev = ([NONE] * N_PREV + [int(a) for a in self.demo[max(0, k - 5 * N_PREV):k:5]])[-N_PREV:]
            self.shown.append(dict(state=s, t=t, idx=self.idx, p=p, prev=prev))
        if k >= len(self.demo) + 50:
            return self._demo_over(iface, None)
        self._press(iface, int(self.demo[k]) if k < len(self.demo) else NONE)

    def _demo_over(self, iface, ms):
        a, z = CFG["clip_from"]
        self.clip_starts = [s for s in self.shown if a <= s["p"] <= z]
        print(time.strftime("%H:%M"), f"Showed the clip run ({ms}): {len(self.clip_starts)} places to practise from", flush=True)
        if not self.clip_starts:
            self.demo = None
        self._rewind(iface, self.home); self.mode = "escape"

    def on_checkpoint_count_changed(self, iface, current, target):
        if self.rewinding or current != target:
            return
        if self.mode == "demo":
            return self._demo_over(iface, iface.get_simulation_state().race_time)
        if self.mode == "drive":
            self._end(iface, iface.get_simulation_state().race_time, FINISH)
        elif self.home is not None:                              # rolled over the line after its run had ended
            self._rewind(iface, self.home); self.mode = "escape"

    # ---------- starting runs ----------
    def _set_speed(self, iface, s):
        if s != self.applied_speed:
            iface.set_speed(s); self.applied_speed = s

    def _press(self, iface, a):
        self.keys_now = tuple(bool(v) for v in ACTIONS[a])
        iface.set_input_state(sim_clear_buffer=False, **{k: bool(v) for k, v in zip(KEYS, ACTIONS[a])})

    def _rewind(self, iface, state):
        self.rewinding = True                                    # rewinding reports checkpoints again: ignore those
        try:
            iface.rewind_to_state(state)
        finally:
            self.rewinding = False

    def _give_up(self, iface):
        self.mode = "restart"
        self.restarts += 1
        iface.give_up()

    def _start(self, iface):
        """Next run: usually the start line, sometimes a practice start further down the track."""
        w, v = self.box.get(self.version)
        if w is not None:
            self.brain.load(w); self.version = v
        self.watching = self.watch_request and self.best_act is not None
        self.watch_request = False
        if self.save_request:
            self.save_request = False; self.disk.put(None)
        if self.stop or self.paused or self.watching:
            self.guess = False
            return self._give_up(iface)
        if self.check is not None:                               # a new best only counts if its keys give it again
            self.checking, self.guess, self.true = True, False, []
            return self._give_up(iface)
        bins = [b for b in self.starts if self.starts[b]]
        self.guess, self.method = False, None
        if not bins or self.rng.random() >= CFG["saved_starts"]:
            self.method = METHODS[self.turn % len(METHODS)]      # the methods take turns
            self.turn += 1
            self.guess = self.method == "guess" and self.box.seen.value > CFG["eps"][1][0]
            if self.home is None:
                return self._give_up(iface)
            # Jump back to the saved start line instead of restarting the race: every restart leaves
            # 200-300 KB behind in the game until it crashes. Runs are identical either way (21 of 21).
            self._rewind(iface, self.home)
            self.mode = "again"                                  # once more in 0.1 s: one jump alone left something behind in 1 of 24
            return self._press(iface, NONE)
        a, z = CFG["focus"]
        w = np.array([CFG["focus_weight"] if a <= b * CFG["bin_m"] <= z else 1.0 for b in bins])
        b = bins[self.rng.choice(len(bins), p=w / w.sum())]
        s = [x[2] for x in self.splits[b]] if self.splits[b] and self.rng.random() < CFG["split_starts"] else self.starts[b]
        if self.clip_starts and self.rng.random() < CFG["clip_share"]:
            s = self.clip_starts
        s = s[self.rng.integers(len(s))]                         # half from its best split times, half from ordinary passes
        if s["p"] <= CFG["swerve_from"][1]:                      # before the hill: the methods take turns here too
            self.method = METHODS[1 + self.practice_turn % (len(METHODS) - 1)]
            self.practice_turn += 1
        self._rewind(iface, s["state"])
        self._begin(iface, s["t"], s)
        self._decide(iface, s["t"], Car(s["state"].data))        # always presses its keys again: the old ones are stale

    def _begin(self, iface, t, s):
        iface.clear_event_buffer()                               # the game keeps every key press (700 bytes each) until it crashes
        self.t0 = self.stuck_t = t
        self.idx = s["idx"] if s else 0
        self.p = self.p0 = self.stuck_p = s["p"] if s else 0.0   # best metres so far
        self.prev = deque(s["prev"] if s else [NONE] * N_PREV, maxlen=N_PREV)
        self.r = defaultdict(list)
        self.sent, self.hold = None, 0
        self.seen_bins = set()
        eps = at(CFG["eps"], self.box.seen.value)
        self.eps = 0.0 if self.guess else eps if eps > 0.5 else eps * self.rng.choice([0.0, 0.3, 1.0, 2.0])
        if s and self.rng.random() < CFG["shake"]:               # shake it up, so it sees more than one line
            self.hold, self.held = int(self.rng.integers(2, 13)), int(self.rng.integers(len(ACTIONS)))
        # Viewers' ideas for the hill. One idea per run, so the graph shows whose idea did what.
        self.zone = self.swerve = self.idea = None
        self.lift = (0, 0)
        if self.method in IDEAS and not (self.guess or self.watching or self.checking):
            self.idea, self.hold = self.method, 0
            if self.idea == "edge":
                self.swerve = self._swerve()
            elif self.idea == "gas":                             # let go of the gas for a moment on the hill
                x = self.rng.uniform(590, 760); self.lift = (x, x + self.rng.uniform(4, 60))
            else:
                self.zone = self.rng.uniform(max(self.p0, CFG["zone"][0]), CFG["zone"][1])
        self.mode = "drive"
        if self.watching:
            self.status = "Watching the best run so far at 1x"
        elif self.checking:
            self.status = f"Checking the new best: {self.check['info']['ms'] / 1000:.2f}s"
        else:
            self.status = f"Round {self.gen}: " + ("best guess" if self.guess else f"practice from {self.p0:.0f} m" if s else f"try {self.car_i + 1} of 100")

    def _swerve(self):
        """The AI drives itself onto the raised edge; at a random point it turns off it, for a random moment.
        (It rides the edge by itself in 7 of 10 runs. An earlier version steered it there and only managed 1 in 8.)"""
        off = self.rng.uniform(585, 700)
        return dict(off=off, end=off + 80, left=int(self.rng.integers(1, 10)), gap=self.rng.random() < 0.3)

    def _steer(self, car):
        """Keys that turn it off the edge, towards the middle (+ is to the left)."""
        w = self.swerve
        if "way" not in w:
            w["way"] = 2 if (car.pos - self.track.line[self.idx]) @ self.track.side[self.idx] > 0 else 1
        w["left"] -= 1
        return 0 if w["gap"] and w["left"] % 2 else w["way"]     # some turn off with taps instead of one long press

    # ---------- one decision ----------
    def _decide(self, iface, t, car=None):
        state = None
        if car is None:
            state = iface.get_simulation_state()
            car = Car(state.data)
            self.r["state"].append(bytes(state.data))
        if not (np.isfinite(car.pos).all() and np.isfinite(car.vel_w).all() and np.isfinite(car.rot).all() and np.isfinite(car.spin_w).all()):
            return self._glitch(iface, t)                        # 2026-12-23: 7 such moments broke the whole brain
        T = self.track
        self.idx, p = T.locate(car.pos, self.idx)
        cap = self.p + 1.5 * np.linalg.norm(car.vel_w) * CFG["decide_ms"] / 1000 + 1
        if p > cap:                                              # can't have really driven that far
            self.clips += 1; p = cap
        self.p = max(self.p, p)
        self.r["path"].append(car.pos)
        if self.p > self.stuck_p + 3:
            self.stuck_p, self.stuck_t = self.p, t
        off = car.pos - T.line[self.idx]
        if np.hypot(off[0], off[2]) > CFG["off_m"] or car.pos[1] < T.floor[self.idx] - 5:
            return self._end(iface, t, OFF)
        if t - self.stuck_t > CFG["stuck_ms"] and t - self.t0 >= 3000:
            return self._end(iface, t, STUCK)
        if t >= CFG["max_ms"]:
            return self._end(iface, t, TIMEOUT)

        if self.watching or self.checking:
            i, keys = len(self.r["path"]) - 1, self.check["act"] if self.checking else self.best_act
            a = int(keys[i]) if i < len(keys) else NONE
            if a != self.sent:
                self._press(iface, a); self.sent = a
            return
        core, look = T.sense(car, self.idx, p, self.prev)
        v = self.brain.values(core, look)
        a, best = int(v.argmax()), True
        if self.zone is not None and self.p >= self.zone:
            self.zone, self.hold, self.held = None, int(self.rng.integers(2, 13)), int(self.rng.integers(len(ACTIONS)))
        if self.swerve is not None and (self.p >= self.swerve["end"] or self.swerve["left"] <= 0):
            self.swerve = None
        if self.swerve is not None and self.p >= self.swerve["off"]:
            g, a = a, self._steer(car)
            best = a == g
        elif self.lift[0] <= self.p < self.lift[1]:
            g, a = a, a % 3 + 3                                  # same steering, no gas
            best = a == g
        elif self.hold > 0:
            a, best, self.hold = self.held, self.held == a, self.hold - 1
        elif self.eps and self.rng.random() < self.eps:          # try something random, sometimes for a while
            g, a = a, int(self.rng.integers(len(ACTIONS)))
            best = a == g
            if self.rng.random() < 0.3:
                self.held, self.hold = a, int(self.rng.integers(1, 6))
        r = self.r
        for k, x in (("core", core), ("look", look), ("act", a), ("greedy", best), ("p", self.p), ("t", t), ("v", v.max())):
            r[k].append(x)
        b = int(self.p // CFG["bin_m"])
        if state is not None and b not in self.seen_bins and self.p0 == 0 and self.p > 5:
            self.seen_bins.add(b)
            start = dict(state=state, t=t, idx=self.idx, p=self.p, prev=list(self.prev))
            if self.rng.random() < 0.3:
                self.starts[b].append(start)
            # split time: how early it is here, plus how well the AI expects to do from here on
            score, top = float(v.max()) + CFG["per_m"] * self.p - CFG["per_ms"] * t, self.splits[b]
            top[:] = [x for x in top if self.runs - x[1] < 5000]     # old expectations go out of date
            same = any(x[2]["t"] == t and abs(x[2]["p"] - self.p) < 0.01 for x in top)   # the best guess often repeats itself
            if not same and (len(top) < CFG["split_keep"] or score > top[-1][0]):
                top.append((score, self.runs, start))
                top.sort(key=lambda x: -x[0])
                del top[CFG["split_keep"]:]
        if a != self.sent:
            self._press(iface, a); self.sent = a
        self.prev.append(a)

    glitches = 0

    def _glitch(self, iface, t):
        """The game gave impossible numbers for the car: throw this run away and start again from a proper restart."""
        self.glitches += 1; self.r = defaultdict(list); self.check, self.checking, self.watching = None, False, False
        print(time.strftime("%H:%M"), f"The game glitched at {self.p:.0f} m, {t} ms (started from {self.p0:.0f} m): run thrown away", flush=True)
        self.home = None
        self._give_up(iface)

    def _end(self, iface, t, end):
        r, fin = self.r, end == FINISH
        if self.watching:
            self.watching = False
            r = self.r = defaultdict(list)
        if self.checking:
            r = self.r = defaultdict(list)
            self._checked(fin and int(t) == self.check["info"]["ms"], int(t) if fin else None)
        end_p = self.track.length if fin else self.p
        info = dict(run=self.runs, seen=self.box.seen.value, wall=round(time.time()), start_m=round(self.p0), end=ENDS[end],
                    ms=int(t) if fin else None, m=round(end_p), guess=bool(self.guess), idea=self.idea, eps=round(float(self.eps), 3), train_s=round(self.train_s, 1))
        brain = None
        if r["act"]:
            act = np.array(r["act"], np.uint8)
            if self.guess:
                info["surprise"] = self._surprise(r, end_p, t, fin)
                info["gas"], info["brake"] = round(float(ACTIONS[act][:, 0].mean()), 2), round(float(ACTIONS[act][:, 1].mean()), 2)
                self.evals.append((fin, t, end_p))
            if fin and self.p0 == 0:
                if self.guess and t < (self.best_guess or 1e9):      # its best brain so far: kept for good
                    brain = np.concatenate([x.numpy().ravel() for pair in self.brain_parts() for x in pair])
                if t < (self.best_ms or 1e9):
                    info["check"] = True
                    self.check = dict(info=info, act=act)
                    self.disk.put(lambda i=info, st=list(r["state"]): self._true_run(i, st, CFG["decide_ms"], False))
                else:
                    self._count_finish(info)
            self.send(dict(core=np.array(r["core"]), look=np.array(r["look"], np.float16), act=act, greedy=np.array(r["greedy"]),
                           p=np.array(r["p"], np.float32), t=np.array(r["t"], np.float32), finish=fin, end_p=end_p, end_t=t))
            self.disk.put((info, act, np.array(r["path"], np.float32)[:len(act)], brain))
            if self.p0 == 0:
                self.best_progress = max(self.best_progress, round(end_p))
            self.flat_alert = bool(self.finishes) and self.train_s - self.last_gain_s > 1800
            self.runs += 1
        if fin:                                                  # leave before the finish screen comes up
            self._rewind(iface, self.home); self.mode = "escape"
        else:
            self._start(iface)

    def _checked(self, ok, ms):
        info, act, states = self.check["info"], self.check["act"], self.true
        self.check, self.checking, self.true = None, False, []
        print(time.strftime("%H:%M"), f"new best {info['ms'] / 1000:.2f} (run {info['run']}):", "replays exactly, counted" if ok else f"does NOT replay (gave {ms}), not counted", flush=True)
        if not ok:
            return
        self.best_act = act
        self._count_finish(info)

        def save():
            with open(self.folder / "confirmed.txt", "a") as o:
                o.write(f"{info['run']}\n")
            self._replay({**info, "check": False}, act)
            self._true_run(info, states, 10, True)
        self.disk.put(save)

    def brain_parts(self):
        b = self.brain
        return [*b.fc, *b.norm, b.out]

    def _surprise(self, r, end_p, end_t, fin):
        """What it expected minus what it got over the next 7 s (0 = it understands the track)."""
        p, t, H = np.array(r["p"]), np.array(r["t"]), CFG["horizon"]
        n, k = len(p), np.arange(len(p)) + H
        over = k >= n
        p1 = np.where(over, end_p, p[np.minimum(k, n - 1)])
        ms = np.where(over & fin, np.minimum(end_t - t, H * CFG["decide_ms"]), H * CFG["decide_ms"])
        return round(float(np.mean(np.array(r["v"]) - (CFG["per_m"] * (p1 - p) - CFG["per_ms"] * ms))), 3)
