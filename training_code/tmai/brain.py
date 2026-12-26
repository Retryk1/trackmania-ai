"""The new brain: learns from its own runs instead of breeding.

Version 4 (current): a bigger brain with better senses, that copies its fastest run.
- 28 senses: the breeding car's 21, plus how far into the race it is and the height of the
  road at 6 points ahead (so it can see the bridge jump coming).
- 64 brain cells instead of 16, so it can learn fine details like "tap left here, not there".
- It starts as an exact copy of its best version: the new senses and cells start switched off.
- Each round: 1 best-guess run + 99 tries that change about 3% of its choices. If a try beats
  its best, it learns that run choice by choice, and only keeps the result if it can now repeat
  every single choice exactly. The game is exact, so its next best guess drives that faster run.
- Safety net: if its best guess is ever slower than its best version, it goes straight back.

Earlier versions: v2 learned by policy gradient with 20 runs a round and drifted much slower;
v3 copied with the small breeding brain, which was too small to copy runs exactly.
"""
import numpy as np

from breeding import N_HIDDEN as OLD_HIDDEN, N_INPUTS as OLD_INPUTS, N_OUTPUTS

N_INPUTS = OLD_INPUTS + 11         # + race time, a 4-value clock, road height at the 6 look-ahead points
N_HIDDEN = 64
A = (N_INPUTS + 1) * N_HIDDEN
SIZE = A + (N_HIDDEN + 1) * N_OUTPUTS

BATCH = 100                # runs per round; run 1 of each round is the brain's "best guess"
TARGET_FLIPS = 0.03        # on its tries, about 3% of choices go the other way
WORSE_BY_MS = 10           # safety net: best guess slower than its best version at all: go back
COPY_MARGIN = 0.2          # copying a run: every choice must be clearly the same, not borderline
COPY_RATE = 0.3
COPY_STEPS = 20000         # it learns while the car waits at the start, so it can take its time
SPLIT_MIN_LEAD_MS = 20     # split times: a try must be this much ahead at a split point to count
SPLIT_MAX_LEAD_MS = 300    # ...but more than this is impossible: a car that fell off and landed
                           # next to a later part of the track, not a real faster stretch
TRIAL_ROUNDS = 5           # a faster stretch gets this many rounds to become a faster finish
# Ultra brain: on 450-950 m (the set-up and the jump) every finish is scored as its time plus
# ULTRA_PULL ms for each metre it was away from the world record's line on average. So a run up to
# about 0.1 s slower can still win if it's clearly closer to the record's line. The real record is
# always kept separately and a faster real finish always wins. Once its best guess drives within
# ULTRA_CLOSE_M of the line, the pull switches off and it's on its own again: time alone.
ULTRA_PULL = 20.0
ULTRA_CLOSE_M = 3.0


def grow(old, rng):
    """Turn a breeding-size brain into the bigger one, driving exactly the same.

    The old cells keep their wiring and ignore the new senses; the new cells get random wiring
    but their outputs start at zero, so they change nothing until it learns."""
    old = np.asarray(old, np.float64)
    a = (OLD_INPUTS + 1) * OLD_HIDDEN
    w1o = old[:a].reshape(OLD_INPUTS + 1, OLD_HIDDEN)
    w2o = old[a:].reshape(OLD_HIDDEN + 1, N_OUTPUTS)
    w1 = np.zeros((N_INPUTS + 1, N_HIDDEN))
    w1[:, OLD_HIDDEN:] = rng.normal(0, 0.5, (N_INPUTS + 1, N_HIDDEN - OLD_HIDDEN))
    w1[:OLD_INPUTS, :OLD_HIDDEN] = w1o[:OLD_INPUTS]          # old senses -> old cells
    w1[N_INPUTS, :OLD_HIDDEN] = w1o[OLD_INPUTS]               # bias row
    w2 = np.zeros((N_HIDDEN + 1, N_OUTPUTS))
    w2[:OLD_HIDDEN] = w2o[:OLD_HIDDEN]
    w2[N_HIDDEN] = w2o[OLD_HIDDEN]                            # bias
    return np.concatenate([w1.ravel(), w2.ravel()])


class Brain:
    def __init__(self, genome, temperature=0.1, best_w=None, best_ms=1e9, worse=0, rng=None, trial=0,
                 pull=0.0, record_ms=1e9):
        self.trial = int(trial)            # rounds left for a faster stretch to prove itself
        self.pull = float(pull)            # ultra brain: ms per metre away from the record's line
        self.record_ms = float(record_ms)  # its fastest real finish (best_ms is the score)
        rng = rng or np.random.default_rng()
        w = np.asarray(genome, np.float64)
        self.w = w.copy() if w.size == SIZE else grow(w, rng)
        self.temperature = float(temperature)
        if best_w is None:
            self.best_w = self.w.copy()
        else:
            b = np.asarray(best_w, np.float64)
            self.best_w = b.copy() if b.size == SIZE else grow(b, rng)
        self.best_ms, self.worse = float(best_ms), int(worse)

    def genome(self):
        return self.w.astype(np.float32)

    def _forward(self, x):
        w1 = self.w[:A].reshape(N_INPUTS + 1, N_HIDDEN)
        w2 = self.w[A:].reshape(N_HIDDEN + 1, N_OUTPUTS)
        xb = np.append(x, 1.0)
        h = np.tanh(xb @ w1)
        hb = np.append(h, 1.0)
        return xb, h, hb, hb @ w2

    def act(self, x, rng, explore):
        """Pick the 4 keys. Best guess: no tries, just its best choice."""
        xb, h, hb, out = self._forward(np.asarray(x, np.float64))
        greedy = out > 0
        if not explore:                     # the record is kept too: split times copy from it
            return tuple(bool(k) for k in greedy), (xb, greedy.astype(np.float64), False)
        p = 1 / (1 + np.exp(-np.clip(out / self.temperature, -30, 30)))
        keys = rng.random(N_OUTPUTS) < p
        return tuple(bool(k) for k in keys), (xb, keys.astype(np.float64), bool((keys != greedy).any()))

    def check_guess(self, ms, real_ms=None):
        """After each round's best-guess run (ms = its score: its time, plus the ultra brain's pull;
        1e9 if it didn't finish; real_ms = its actual time). True if sent back to its best version."""
        real_ms = ms if real_ms is None else real_ms
        if ms < self.best_ms or real_ms < self.record_ms:         # a new best: keep it for good
            self.best_w, self.best_ms, self.worse, self.trial = self.w.copy(), ms, 0, 0
            self.record_ms = min(self.record_ms, real_ms)
            return False
        if self.trial > 0:                  # on trial with a faster stretch: give it a few rounds
            self.trial -= 1
            if self.trial == 0:
                self.w = self.best_w.copy()
                return True
            return False
        if ms > self.best_ms + WORSE_BY_MS:
            self.w = self.best_w.copy()
            return True
        return False

    def copy_best(self, runs, splits=True):
        """runs: (steps, finish_ms or None, split times) for every run of the round; runs[0] is
        the best guess. Returns (ms or lead, result).

        1. If a try finished faster than its best: learn that whole run (as before).
        2. Otherwise, split times: if a try got to some point on the track clearly sooner than the
           best guess did (even if it crashed later), learn that try up to that point and the best
           guess's own driving after it, then give it TRIAL_ROUNDS rounds to turn the faster
           stretch into a faster finish. If it doesn't, the safety net puts it back."""
        runs = [r if len(r) == 4 else (*r, r[1]) for r in runs]  # (steps, score, splits, real ms)
        flips = sum(rec[2] for steps, *_ in runs[1:] for rec in steps)      # tries only, not the
        total = sum(len(steps) for steps, *_ in runs[1:])                   # best guess
        rate = flips / max(total, 1)
        self.temperature *= float(np.clip((TARGET_FLIPS / max(rate, 1e-3)) ** 0.5, 0.5, 2.0))
        self.temperature = float(np.clip(self.temperature, 0.002, 5.0))
        done = [(ms, steps, real) for steps, ms, _, real in runs[1:] if ms is not None and steps]
        # a faster real finish always wins; otherwise the best score (= time while there's no pull)
        faster = [d for d in done if d[2] < self.record_ms]
        better = faster or [d for d in done if d[0] < self.best_ms]
        if better:
            ms, steps, real = min(better, key=lambda d: (d[2], d[0]) if faster else (d[0], d[2]))
            if self._learn(steps):
                self.trial = 0
                return real, "copied"
            return real, "couldn't copy exactly"

        g_steps, _, g_marks, _ = runs[0]
        best = None                                               # (lead ms, try, split number)
        for steps, _, marks, _ in (runs[1:] if splits and g_steps else []):
            for k in range(1, min(len(marks), len(g_marks))):
                lead = g_marks[k][0] - marks[k][0]
                if (SPLIT_MIN_LEAD_MS <= lead <= SPLIT_MAX_LEAD_MS
                        and (best is None or lead > best[0])):
                    best = (lead, steps, marks, k)
        if best is None:
            return (min(d[2] for d in done) if done else None), "not faster"
        lead, steps, marks, k = best
        cut, g_cut = marks[k][1], g_marks[k][1]
        if self._learn(steps[:cut] + g_steps[g_cut:]):
            if self.trial == 0:
                self.trial = TRIAL_ROUNDS
            return (lead, (k + 1) * 50), "faster stretch"
        return (lead, (k + 1) * 50), "couldn't copy exactly"

    def _learn(self, steps):
        """Train until the brain's own choices match these decisions exactly. True if they do."""
        X = np.array([rec[0] for rec in steps])                   # what the car sensed (+ bias 1)
        Y = np.array([rec[1] for rec in steps]) * 2 - 1           # what it pressed: +1 / -1
        w = self.w.copy()
        for _ in range(COPY_STEPS):
            w1 = w[:A].reshape(N_INPUTS + 1, N_HIDDEN)
            w2 = w[A:].reshape(N_HIDDEN + 1, N_OUTPUTS)
            H = np.tanh(X @ w1)
            Hb = np.hstack([H, np.ones((len(X), 1))])
            out = Hb @ w2
            short = (Y * out) < COPY_MARGIN                       # choices not yet firmly copied
            if not short.any():
                break
            dout = -(Y * short)
            g2 = Hb.T @ dout
            g1 = X.T @ ((dout @ w2[:N_HIDDEN].T) * (1 - H * H))
            w -= COPY_RATE * np.concatenate([g1.ravel(), g2.ravel()]) / len(X)
        w1 = w[:A].reshape(N_INPUTS + 1, N_HIDDEN)
        w2 = w[A:].reshape(N_HIDDEN + 1, N_OUTPUTS)
        same = ((np.hstack([np.tanh(X @ w1), np.ones((len(X), 1))]) @ w2 > 0) == (Y > 0)).all()
        if same:
            self.w = w
        return bool(same)
