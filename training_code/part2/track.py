"""Where the car is on the track, and what the AI senses."""
import numpy as np

from config import CFG, LINE

KEYS = ("accelerate", "brake", "left", "right")
ACTIONS = np.array([(g, b, l, r) for g, b in ((1, 0), (0, 0), (0, 1), (1, 1)) for l, r in ((0, 0), (1, 0), (0, 1))], bool)
N_PREV = 4                                                       # it remembers its last 4 choices
AHEAD = np.array([8 * k for k in range(1, 21)] + [160 + 16 * k for k in range(1, 21)])   # road points up to 480 m ahead
WAVES = np.array([1448, 700, 350, 150, 60.0])
N_CORE, N_LOOK = 60, 3 * len(AHEAD)
N_IN = N_CORE + N_LOOK + 1                                       # +1: how much of the 7 seconds is left


class Track:
    def __init__(self, line=None):
        self.line = np.load(LINE) if line is None else line
        n = len(self.line)
        self.length = float(n - 1)
        i = np.arange(n)
        t = self.line[np.minimum(i + 3, n - 1)] - self.line[np.maximum(i - 3, 0)]
        self.tan = t / np.linalg.norm(t, axis=1, keepdims=True)
        s = np.cross([0.0, 1.0, 0.0], self.tan)
        self.side = s / np.linalg.norm(s, axis=1, keepdims=True)
        past = self.line[-1] + self.tan[-1] * np.arange(1, AHEAD[-1] + 2)[:, None]
        self.long = np.concatenate([self.line, past])            # keeps going straight after the finish
        self.floor = np.array([self.line[max(0, k - 20):k + 150, 1].min() for k in range(n)])

    def locate(self, pos, idx):
        """Exact metres along the line, searching only near where it was (never the whole track:
        that is how Part 1's falling cars got credit for a later piece of road)."""
        lo, hi = max(0, idx - 5), min(len(self.line), idx + 40)
        d = self.line[lo:hi] - pos
        j = lo + int(np.einsum("ij,ij->i", d, d).argmin())
        best, p = 1e18, float(j)
        for a in (j - 1, j):
            if 0 <= a < len(self.line) - 1:
                v = self.line[a + 1] - self.line[a]
                f = min(max(float((pos - self.line[a]) @ v / (v @ v)), 0.0), 1.0)
                e = pos - self.line[a] - f * v
                if e @ e < best:
                    best, p = float(e @ e), a + f
        return j, p

    def sense(self, car, idx, p, prev):
        """(core senses, road ahead). No race clock: practice starts would make it a lie."""
        t, s, off = self.tan[idx], self.side[idx], car.pos - self.line[idx]
        fwd = car.rot[:, 2]
        w = 2 * np.pi * p / WAVES
        core = np.concatenate([
            car.vel / (20, 20, 50), car.spin / 3, car.rot[1],
            (fwd @ t, fwd @ s, car.vel_w @ s / 20, car.vel_w @ t / 80, off @ s / 10, off[1] / 5,
             np.sqrt(car.vel_w @ car.vel_w) / 80),
            car.damper * 10, car.touch, car.slide,
            (car.wall, car.coast, np.clip(car.turn, -3, 3), car.rpm / 10000, car.gear / 5),
            ACTIONS[prev].ravel(), (p / self.length,), np.sin(w), np.cos(w)]).astype(np.float32)
        look = ((self.long[idx + AHEAD] - car.pos) @ car.rot / (AHEAD[:, None] + 10)).ravel().astype(np.float32)
        return np.clip(core, -10, 10), np.clip(look, -10, 10)
