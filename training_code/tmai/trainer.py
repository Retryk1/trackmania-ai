"""Drives the cars in the game, scores them and saves every attempt."""
import json
import threading
import time

import numpy as np
from tminterface.client import Client

import brain as rl
import breeding as br
from common import DATA, DECIDE_EVERY_MS, KEYS, TARGETS, car_axes

MAX_RACE_MS = 30000        # give up after 30 seconds of race time
STUCK_MS = 2000            # less than 3 m of progress in 2 s: stuck
OFF_TRACK_M = 30           # this far from the road: off the track
SPLIT_M = 50               # split times every 50 m along the track
ULTRA_FROM_M, ULTRA_TO_M = 450, 950   # ultra brain: where it's pulled toward the record's line
ULTRA_ON = False                      # switched off at round 1066: it made the car stop jumping
LOOKAHEAD_M = (5, 10, 20, 35, 55, 80)
FLAT_WINDOW_S = 30 * 60    # the "hit the wall" rule: 30 minutes of training...
FLAT_GAIN_S = 0.05         # ...with less than 0.05 s of improvement

FINISH, TIMEOUT, STUCK, OFF_TRACK = 0, 1, 2, 3
END_NAMES = {FINISH: "finished", TIMEOUT: "out of time", STUCK: "stuck", OFF_TRACK: "crashed off the track"}
NO_KEYS = (False, False, False, False)


def sense(state, line, idx, prev):
    """The 21 numbers the brain sees: its speed, where the road is, its last keys."""
    pos = np.asarray(state.position, dtype=np.float64)
    vel = np.asarray(state.velocity, dtype=np.float64)
    fwd, left, up = car_axes(state)
    n = len(line)
    tangent = line[min(idx + 1, n - 1)] - line[max(idx - 1, 0)]
    tangent /= np.linalg.norm(tangent) + 1e-9
    road_left = np.cross([0.0, 1.0, 0.0], tangent)
    road_left /= np.linalg.norm(road_left) + 1e-9
    x = [vel @ fwd / 100, vel @ left / 30, vel @ up / 30,
         (pos - line[idx]) @ road_left / 10,
         fwd @ road_left, fwd @ tangent]
    for k in LOOKAHEAD_M:
        p = line[min(idx + k, n - 1)] - pos
        x += [p @ left / 50, p @ fwd / 50]
    x += [float(prev[3]) - float(prev[2]), float(prev[0]), float(prev[1])]
    return np.asarray(x, dtype=np.float32)


def sense_more(state, line, idx, prev, t):
    """The bigger brain's 32 senses: the 21 above, plus a clock (how far into the race it is, and
    4 values ticking every 1 s and every 0.25 s, so moments in a row look clearly different),
    plus how much higher or lower the road is at the 6 look-ahead points (it sees the bridge coming)."""
    pos = np.asarray(state.position, dtype=np.float64)
    n = len(line)
    clock = [f(2 * np.pi * t / period) for period in (1000, 250) for f in (np.sin, np.cos)]
    extra = [t / 20000] + clock + [(line[min(idx + k, n - 1)][1] - pos[1]) / 20 for k in LOOKAHEAD_M]
    return np.concatenate([sense(state, line, idx, prev), np.asarray(extra, np.float32)])


def pack(keys):
    return sum(1 << i for i, k in enumerate(keys) if k)


def unpack(code):
    return tuple(bool(code >> i & 1) for i in range(4))


class Trainer(Client):
    def __init__(self, line, fresh=False):
        super().__init__()
        self.line, self.n = line, len(line)
        self.rng = np.random.default_rng()
        # Set by the control panel
        self.speed = 25
        self.paused = False
        self.watch_request = False
        self.save_request = False
        # Shown by the control panel
        self.connected = False
        self.keys_now = NO_KEYS
        self.watching = False
        self.status = "Waiting for the game..."
        self.flat_alert = False
        self.flat_for_s = 0.0
        self.thinking = False              # the brain is learning between rounds
        self.wr_at = self._load_wr_line()
        self.ultra = False                 # the ultra brain is on (studies the world record's line)
        (DATA / "PARK").unlink(missing_ok=True)
        self._load(fresh)
        self.mode = "restart"
        self.applied_speed = None
        self.last_wall = None
        self.steps = self.restarts = 0
        self.start_state, self.t0, self.sent = None, 0, None

    # ---------- saving and loading ----------
    def _load_wr_line(self):
        """Where the world record (oli10, 18.23) was at every metre of our track line, or None."""
        f = DATA / "wr_line.npy"
        if not f.exists():
            return None
        from wr_line import progress
        wr = np.load(f)[:, 1:]
        j, _, _ = progress(wr, self.line)
        j = np.maximum.accumulate(j).astype(float)
        j += np.arange(len(j)) * 1e-6                     # strictly increasing for interpolation
        m = np.arange(self.n)
        return np.column_stack([np.interp(m, j, wr[:, k]) for k in range(3)])

    def _load(self, fresh):
        (DATA / "gens").mkdir(parents=True, exist_ok=True)
        state = DATA / "state.npz"
        if state.exists() and not fresh:
            s = np.load(state, allow_pickle=True)
            self.gen = int(s["gen"])
            self.genomes = list(s["genomes"])
            self.parents = [tuple(p) for p in s["parents"]]
            self.train_s, self.attempts = float(s["train_s"]), int(s["attempts"])
            self.best_score, self.best_progress = float(s["best_score"]), int(s["best_progress"])
            self.best_keys = s["best_keys"] if s["best_keys"].size else None
            self.stale = int(s["stale"])
            self.phase = str(s["phase"]) if "phase" in s else "breeding"
            if self.phase == "brain":
                self.brain = rl.Brain(s["brain_w"], float(s["brain_temp"]), best_w=s["brain_best_w"],
                                      best_ms=float(s["brain_best_ms"]), worse=int(s["brain_worse"]),
                                      rng=self.rng)        # (a trial in progress is not resumed:
                                                           #  it picks up from its best version)
                self.parents = [(-1, -1)] * rl.BATCH
                self.brain.w = self.brain.best_w.copy()   # always pick up from its best version
                version = int(s["brain_version"]) if "brain_version" in s else 0
                if version >= 5:
                    self.brain.pull = float(s["brain_pull"])
                    self.brain.record_ms = float(s["brain_record_ms"])
                    self.ultra = self.brain.pull > 0
                elif self.wr_at is not None and ULTRA_ON:
                    self.ultra = True
                    # Ultra brain: pulled toward the world record's line. Its scores now include
                    # the pull, so its first best guess sets the new mark for the safety net.
                    self.brain.pull = rl.ULTRA_PULL
                    self.brain.record_ms = self.brain.best_ms
                    self.brain.best_ms = 1e9
                    self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=self.gen,
                                                       attempt=self.attempts, brain="ultra brain",
                                                       what="ultra brain switched on: it studies the "
                                                            "world record's line (oli10, 18.23)"))
                if (int(s["brain_version"]) if "brain_version" in s else 0) < 4:
                    # The bigger brain launches with gas only, so its runs change a little:
                    # its first best guess sets the new mark for the safety net
                    self.brain.best_ms = 1e9
                    self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=self.gen,
                                                       attempt=self.attempts, brain="big brain",
                                                       what="bigger brain switched on"))
            log = DATA / "finishes.jsonl"
            self.finishes = [json.loads(l) for l in log.read_text().splitlines() if l] if log.exists() else []
        else:
            self.gen = 1
            self.genomes = [br.random_genome(self.rng) for _ in range(br.POPULATION)]
            self.parents = [(-1, -1)] * br.POPULATION
            self.train_s, self.attempts = 0.0, 0
            self.best_score, self.best_progress, self.best_keys, self.stale = -1e18, 0, None, 0
            self.finishes = []
            self.phase = "breeding"
        self.best_time = min((f["ms"] for f in self.finishes), default=None)
        self.car_i = 0
        self.results = [None] * self.group_size
        self.gen_best_score = self.best_score

    @property
    def brain_name(self):
        """Which dot color its finishes get on the graph."""
        return "ultra brain" if self.ultra else "split times"

    @property
    def group_size(self):
        """Cars per generation while breeding, runs per learning step for the new brain."""
        return rl.BATCH if self.phase == "brain" else br.POPULATION

    def start_brain(self):
        """Switch to the new brain, starting from the best breeding car (car 1 of this generation)."""
        self.phase = "brain"
        self.brain = rl.Brain(self.genomes[0])
        self.genomes = [self.brain.genome()]
        self.parents = [(-1, -1)] * rl.BATCH
        self.car_i = 0
        self.results = [None] * rl.BATCH
        self.flat_alert = False
        (DATA / "ALERT.txt").unlink(missing_ok=True)
        self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=self.gen, attempt=self.attempts,
                                           brain="brain", what="new brain switched on"))
        self.save_state()

    def save_state(self):
        extra = {}
        if self.phase == "brain":
            b = self.brain
            extra = dict(brain_w=b.w, brain_temp=b.temperature, brain_version=5,
                         brain_best_w=b.best_w, brain_best_ms=b.best_ms, brain_worse=b.worse,
                         brain_pull=b.pull, brain_record_ms=b.record_ms)
        np.savez(DATA / "state.npz", gen=self.gen, genomes=np.array(self.genomes),
                 parents=np.array(self.parents), train_s=self.train_s, attempts=self.attempts,
                 best_score=self.best_score, best_progress=self.best_progress,
                 best_keys=self.best_keys if self.best_keys is not None else np.zeros(0, np.uint8),
                 stale=self.stale, phase=self.phase, **extra)

    def _save_generation(self):
        """Every attempt of this generation: keys, path, score, result, both parents."""
        r = self.results
        steps = max(len(a["keys"]) for a in r)
        keys = np.full((len(r), steps), 255, np.uint8)
        path = np.full((len(r), steps + 1, 3), np.nan, np.float32)
        for i, a in enumerate(r):
            keys[i, :len(a["keys"])] = a["keys"]
            path[i, :len(a["path"])] = a["path"]
        np.savez_compressed(
            DATA / "gens" / f"gen_{self.gen:05d}.npz", keys=keys, path=path,
            score=[a["score"] for a in r], finish_ms=[a["finish_ms"] for a in r],
            progress_m=[a["progress"] for a in r], end=[a["end"] for a in r],
            end_ms=[a["end_ms"] for a in r], parents=np.array(self.parents),
            genomes=np.array(self.genomes), train_s=self.train_s)

    def _log(self, name, entry):
        with open(DATA / name, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # ---------- the game calls these ----------
    def on_registered(self, iface):
        # Answer right away: anything slow here makes TMInterface drop the connection
        self.connected = True
        self.status = "Connected"

    def on_deregistered(self, iface):
        self.connected = False

    def on_run_step(self, iface, t):
        self.connected = True
        self.steps += 1
        if self.steps == 1:                # first contact: start clean
            self.applied_speed = None
            self._restart(iface)
            return
        now = time.perf_counter()
        if self.mode == "drive" and not self.watching and self.last_wall is not None:
            self.train_s += now - self.last_wall
        self.last_wall = now

        if self.mode == "escape":          # back from the finish line: now restart normally
            iface.give_up()
            self.mode = "restart"
            return
        if t < 0:                          # countdown after a restart
            if self.mode == "restart":
                self.mode = "countdown"
                iface.set_input_state(sim_clear_buffer=False, **dict(zip(KEYS, NO_KEYS)))
            return
        if self.mode == "countdown":
            if self.start_state is None and t == 0:
                self.start_state = iface.get_simulation_state()   # the car on the start line at 0.00
            self._begin(iface, t)
        elif self.mode == "hold":          # paused, or the brain is learning: the car waits
            if not self.paused and not self.thinking:
                self._restart(iface)
            return
        if self.mode == "drive" and (t - self.t0) % DECIDE_EVERY_MS == 0:
            self._step(iface, t - self.t0)

    def on_checkpoint_count_changed(self, iface, current, target):
        if current == target and self.mode != "drive" and self.start_state is not None:
            # A car crossed the line just after its attempt was already ended for another
            # reason: still skip the finish screen, or the game stops talking to us
            print(f"Late finish caught (mode {self.mode}) - skipped the finish screen", flush=True)
            iface.rewind_to_state(self.start_state)
            self.mode = "escape"
            return
        if self.mode == "drive" and current == target:
            ms = iface.get_simulation_state().race_time
            self.finish_restart = True
            self._end(iface, ms, FINISH, finish_ms=ms)
            self.finish_restart = False

    # ---------- one attempt ----------
    def _set_speed(self, iface, speed):
        if speed != self.applied_speed:
            iface.set_speed(speed)
            self.applied_speed = speed

    def _restart(self, iface):
        if self.save_request:
            self.save_state()
            self.save_request = False
        self.restarts += 1
        self.mode = "restart"
        if getattr(self, "finish_restart", False) and self.start_state is not None:
            # Jumping back to the start skips the finish screen; the next tick then does a
            # normal restart, because only normal restarts give exactly repeatable runs
            iface.rewind_to_state(self.start_state)
            self.mode = "escape"
        elif getattr(self, "finish_restart", False):
            self.needs_give_up = True      # train.py presses restart once the finish screen is up
        else:
            iface.give_up()

    def _begin(self, iface, t):
        self.t0 = t
        if self.paused:
            self._set_speed(iface, 1)
            self.mode, self.status = "hold", "Paused"
            return
        if self.thinking:                  # the brain is learning its fastest run: wait for it
            self.mode = "hold"
            return
        self.watching = self.watch_request and self.best_keys is not None
        self.watch_request = False
        if self.phase == "brain":
            self.explore = self.car_i != 0        # run 1 of each batch: the brain's best guess
        else:
            self.genome = self.genomes[self.car_i]
        self.a_keys, self.a_path = [], []
        self.a_steps, self.a_rew, self.rew_idx = [], [], 0
        self.a_marks = []                  # split times: (ms, decision number) at every SPLIT_M metres
        self.a_idx = []                    # metres along the track at each decision (ultra brain)
        self.idx = self.best_idx = self.stuck_ref = 0
        self.stuck_t = 0
        self.prev = NO_KEYS
        self.sent = None                   # first decision always sends all 4 keys
        self.mode = "drive"
        if self.watching:
            self.status = "Watching the best run so far at 1x"
        elif self.phase == "brain":
            self.status = (f"New brain, round {self.gen}: " +
                           ("best guess" if not self.explore else f"try {self.car_i + 1} of {rl.BATCH}"))
        else:
            self.status = f"Generation {self.gen}, car {self.car_i + 1} of {br.POPULATION}"

    def _reward_progress(self):
        """While the new brain learns: each metre gained is credited to the decision before it."""
        if self.a_rew:
            self.a_rew[-1] += (self.best_idx - self.rew_idx) / 10
        self.rew_idx = self.best_idx

    def _step(self, iface, t):
        if t == 100:                       # change speed a moment after the start, never right at it
            self._set_speed(iface, 1 if self.watching else self.speed)
        s = iface.get_simulation_state()
        pos = np.asarray(s.position, dtype=np.float64)
        self.a_path.append(pos)
        lo, hi = max(0, self.idx - 5), min(self.n, self.idx + 40)
        d = np.linalg.norm(self.line[lo:hi] - pos, axis=1)
        j = int(np.argmin(d))
        self.idx = lo + j
        before = self.best_idx
        self.best_idx = max(self.best_idx, self.idx)
        self.a_idx.append(self.idx)
        while (len(self.a_marks) + 1) * SPLIT_M <= self.best_idx and self.a_steps is not None:
            # passed a split point during the last 50 ms: estimate the exact moment
            mark = (len(self.a_marks) + 1) * SPLIT_M
            frac = (mark - before) / max(self.best_idx - before, 1e-9)
            self.a_marks.append((t - DECIDE_EVERY_MS + frac * DECIDE_EVERY_MS, len(self.a_keys)))
        if self.idx >= self.stuck_ref + 3:
            self.stuck_ref, self.stuck_t = self.idx, t

        # Off the track: too far to the side, or below every bit of road nearby. (It used to be
        # "10 m below the road right here", which killed every car that jumped off the bridge
        # onto the road below, so the AI learned to brake to stay on the bridge.)
        side = np.linalg.norm((pos - self.line[self.idx])[[0, 2]])
        floor = self.line[max(0, self.idx - 20):min(self.n, self.idx + 150), 1].min()
        if side > OFF_TRACK_M or pos[1] < floor - 5:
            return self._end(iface, t, OFF_TRACK)
        if t >= 3000 and t - self.stuck_t > STUCK_MS:
            return self._end(iface, t, STUCK)
        if t >= MAX_RACE_MS:
            return self._end(iface, t, TIMEOUT)

        if self.watching:
            i = len(self.a_keys)
            keys = unpack(int(self.best_keys[i])) if i < len(self.best_keys) else NO_KEYS
        elif self.phase == "brain":
            x = sense_more(s, self.line, self.idx, self.prev, t)
            keys, rec = self.brain.act(x, self.rng, self.explore)
            if t == 0:                     # launch like a human holding forward: gas only, no brake
                keys = (True, False, False, False)
                if rec is not None:
                    rec = (rec[0], np.array([1.0, 0.0, 0.0, 0.0]), rec[2])
            if rec is not None:
                self.a_steps.append(rec)
        else:
            keys = tuple(bool(k) for k in br.decide(self.genome, sense(s, self.line, self.idx, self.prev)))
        self.a_keys.append(pack(keys))
        if keys != self.sent:
            iface.set_input_state(sim_clear_buffer=False, **dict(zip(KEYS, keys)))
            self.sent = keys
        self.prev = self.keys_now = keys

    def _end(self, iface, t, end, finish_ms=-1):
        self.keys_now = NO_KEYS
        if self.watching:
            self.watching = False
            self.status = "Back to training"
            return self._restart(iface)

        score = 1e7 - finish_ms if end == FINISH else self.best_idx * 1000 - t
        a = dict(keys=np.array(self.a_keys, np.uint8), path=np.array(self.a_path, np.float32),
                 score=score, finish_ms=finish_ms, progress=self.best_idx, end=end, end_ms=t)
        if self.phase == "brain" and self.a_steps:
            # (named ultra_score: "score" above is the run's score for the panel, used just below)
            real = finish_ms if end == FINISH else None
            ultra_score = real
            if real is not None and self.brain.pull > 0 and self.wr_at is not None:
                a["wr_m"] = self._wr_distance()
                ultra_score = real + self.brain.pull * a["wr_m"]
            a["learn"] = (self.a_steps, ultra_score, self.a_marks, real)
        self.results[self.car_i] = a
        self.attempts += 1
        self.best_progress = max(self.best_progress, self.best_idx)
        if score > self.best_score:
            self.best_score, self.best_keys = score, a["keys"]
        if end == FINISH:
            self._on_finish(finish_ms)
            self._save_replay(a["keys"], finish_ms)

        self.car_i += 1
        if self.car_i == self.group_size:
            if self.phase == "brain":
                self._next_brain_round()
            else:
                self._next_generation()
        self._restart(iface)

    def _wr_distance(self):
        """Ultra brain: average distance (m) from the world record's line over 450-950 m, comparing
        the car with where the record was at the same point of the track. Sideways only: height is
        left out, because counting it rewarded dropping into the low lane beside the wall."""
        idx = np.asarray(self.a_idx)
        path = np.asarray(self.a_path)[:len(idx)]
        m = (idx >= ULTRA_FROM_M) & (idx <= ULTRA_TO_M)
        if not m.any():
            return 50.0
        d = path[m][:, [0, 2]] - self.wr_at[idx[m]][:, [0, 2]]
        return float(np.linalg.norm(d, axis=1).mean())

    def _next_brain_round(self):
        """Save every run of this round, then the brain learns from all of them."""
        self.genomes = [self.brain.genome()]
        self._save_generation()
        guess = self.results[0]
        g_learn = guess.get("learn")
        g_score = g_learn[1] if g_learn and g_learn[1] is not None else 1e9
        g_real = guess["finish_ms"] if guess["end"] == FINISH else 1e9
        reverted = self.brain.check_guess(g_score, g_real)
        if self.brain.pull > 0 and "wr_m" in guess and guess["wr_m"] < rl.ULTRA_CLOSE_M and not reverted:
            # it drives the record's line now: switch the pull off, from here it's on its own
            self.brain.pull = 0.0
            self.brain.best_ms = g_real
            self.brain.best_w = self.brain.w.copy()
            print(f"Round {self.gen}: it drives the world record's line ({guess['wr_m']:.1f} m away) - "
                  f"the pull is off, it's on its own now", flush=True)
            self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=self.gen, attempt=self.attempts,
                                               brain="ultra brain", ms=int(g_real),
                                               what=f"learned the world record's line ({guess['wr_m']:.1f} m away, "
                                                    f"{g_real / 1000:.2f}s): now improving on its own"))
        if reverted:
            self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=self.gen, attempt=self.attempts,
                                               brain=self.brain_name, what="safety net: back to its best version "
                                               f"(record {self.brain.record_ms / 1000:.2f}s)"))
        # Learning takes a moment: do it beside the game, while the car waits at the start.
        # (It used to skip this after the safety net, throwing away any faster finish in that round.
        #  After a safety net, only whole faster finishes count: its best guess came from the
        #  version it just threw away, so split times against it would mean nothing.)
        no_run = ([], None, [])
        runs = [guess.get("learn", no_run)] + [a.get("learn", no_run) for a in self.results[1:]]
        gen = self.gen
        self.thinking = True
        self.status = f"New brain, round {gen}: learning its fastest run..."

        def think():
            try:
                ms, result = self.brain.copy_best(runs, splits=not reverted)
                if result == "faster stretch":
                    lead, metres = ms
                    print(f"Round {gen}: a try was {lead / 1000:.2f}s ahead at {metres} m - "
                          f"learning that stretch ({self.brain.trial} rounds to prove it)", flush=True)
                    self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=gen,
                                                       attempt=self.attempts, brain=self.brain_name,
                                                       what=f"kept a faster stretch: {lead / 1000:.2f}s "
                                                            f"ahead at {metres} m"))
                elif ms is not None and result != "not faster":
                    print(f"Round {gen}: {result}", flush=True)
                if result == "copied":
                    self._log("highlights.jsonl", dict(train_s=round(self.train_s, 1), gen=gen,
                                                       attempt=self.attempts, brain=self.brain_name, ms=int(ms),
                                                       what=(f"copied its fastest run ({ms / 1000:.2f}s)"
                                                             if ms <= self.brain.record_ms else
                                                             f"moved closer to the world record's line "
                                                             f"({ms / 1000:.2f}s)")))
            finally:
                self._round_done()
                self.thinking = False

        threading.Thread(target=think, daemon=True).start()
        return

    def _round_done(self):
        self.genomes = [self.brain.genome()]
        self.gen += 1
        self.car_i = 0
        self.results = [None] * rl.BATCH
        self._check_flat()
        self.save_state()
        self._park_if_asked()

    def _park_if_asked(self):
        """A file called PARK in the run folder: after this round, wait on the start line, so the AI
        can be stopped safely (stopped mid-run, the car rolls on with its keys held and can cross
        the finish line by itself, which leaves the game stuck on the finish screen)."""
        if (DATA / "PARK").exists():
            self.paused = True
            print(f"Parked on the start line after round {self.gen - 1}: safe to stop", flush=True)

    def _on_finish(self, ms):
        entry = dict(train_s=round(self.train_s, 1), ms=int(ms), gen=self.gen, car=self.car_i,
                     brain=self.brain_name if self.phase == "brain" else self.phase, attempt=self.attempts)
        self.finishes.append(entry)
        self._log("finishes.jsonl", entry)
        old = self.best_time
        if old is None or ms < old:
            self.best_time = ms
            what = "first finish" if old is None else "new best time"
            for name, target in TARGETS.items():
                if ms / 1000 < target <= (old or 1e9) / 1000:
                    what = f"beat {name}"
            self._log("highlights.jsonl", dict(entry, what=what))
        self._check_flat()

    def _save_replay(self, keys, ms):
        """Every finish is saved as a TMInterface input file, so the game can replay it exactly.

        A key chosen at race time t is applied on the next tick, at t + 10 ms."""
        lines, held = [], NO_KEYS
        names = ("up", "down", "left", "right")
        for i, code in enumerate(list(keys) + [0]):
            now, at = unpack(int(code)), self.t0 + i * DECIDE_EVERY_MS + 10
            for k in range(4):
                if now[k] != held[k]:
                    lines.append(f"{at} {'press' if now[k] else 'rel'} {names[k]}")
            held = now
        folder = DATA / "replays"
        folder.mkdir(exist_ok=True)
        name = f"{ms / 1000:06.2f}s_gen{self.gen:05d}_car{self.car_i + 1:03d}.txt"
        (folder / name).write_text("\n".join(lines) + "\n")

    def _check_flat(self):
        """Has the best time stopped improving for 30 minutes of training?"""
        if not self.finishes:
            return
        since_first = self.train_s - self.finishes[0]["train_s"]
        then = min((f["ms"] for f in self.finishes if f["train_s"] <= self.train_s - FLAT_WINDOW_S), default=None)
        if since_first >= FLAT_WINDOW_S and then is not None and (then - self.best_time) / 1000 < FLAT_GAIN_S:
            if not self.flat_alert:
                self.flat_alert = True
                (DATA / "ALERT.txt").write_text(f"The best time has been flat for 30 minutes of training "
                                                f"(best {self.best_time / 1000:.2f}s). Ready for the new brain?")
        last_gain = max((f["train_s"] for f in self.finishes if f["ms"] <= self.best_time), default=0)
        self.flat_for_s = self.train_s - last_gain

    def _next_generation(self):
        self._save_generation()
        gen_top = max(a["score"] for a in self.results)
        self.stale = 0 if gen_top > self.gen_best_score else self.stale + 1
        self.gen_best_score = max(self.gen_best_score, gen_top)
        boost = 3.0 if self.stale >= br.STUCK_GENERATIONS else 1.0
        scores = [a["score"] for a in self.results]
        self.genomes, self.parents = br.next_generation(self.genomes, scores, self.rng, boost)
        self.gen += 1
        self.car_i = 0
        self.results = [None] * br.POPULATION
        self._check_flat()
        self.save_state()
