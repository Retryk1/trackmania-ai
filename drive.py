"""Watch the AIs drive A03-Race, live.

    python drive.py part1            the small AI from the first video (18.68)
    python drive.py part2            the big AI from the second video (18.18)
    python drive.py part2 --laps 5   more laps
    python drive.py part2 --speed 5  faster than real time
    python drive.py test             checks the download without the game

No key presses are saved in here. Each AI looks at the car and picks its own keys, over and over, until the finish.
Needs TrackMania Nations Forever opened through TMInterface 1.4.3, with A03-Race loaded. See README.md.
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ("accelerate", "brake", "left", "right")
NO_KEYS = (False, False, False, False)
LINE = np.load(HERE / "brains" / "track_line.npy")               # the middle of the road, one point per metre


# ------------------------------------------------------------------ Part 1: 2,372 numbers, 20 decisions a second
class Part1:
    name, every_ms, best = "Part 1 AI", 50, 18680
    AHEAD, IN, HIDDEN = (5, 10, 20, 35, 55, 80), 32, 64

    def __init__(self):
        w = np.load(HERE / "brains" / "part1_18.68.npy").astype(np.float64)
        self.size, a = w.size, (self.IN + 1) * self.HIDDEN
        self.w1, self.w2 = w[:a].reshape(self.IN + 1, self.HIDDEN), w[a:].reshape(self.HIDDEN + 1, 4)

    def start(self):
        self.idx, self.prev = 0, NO_KEYS

    def sense(self, s, t):
        pos, vel = np.asarray(s.position, np.float64), np.asarray(s.velocity, np.float64)
        m = np.array(s.rotation_matrix, np.float64).reshape(3, 3)
        fwd, left, up = m[:, 2], m[:, 0], m[:, 1]
        lo, hi, n = max(0, self.idx - 5), min(len(LINE), self.idx + 40), len(LINE)
        i = self.idx = lo + int(np.argmin(np.linalg.norm(LINE[lo:hi] - pos, axis=1)))
        road = LINE[min(i + 1, n - 1)] - LINE[max(i - 1, 0)]
        road = road / (np.linalg.norm(road) + 1e-9)
        side = np.cross([0.0, 1.0, 0.0], road)
        side /= np.linalg.norm(side) + 1e-9
        x = [vel @ fwd / 100, vel @ left / 30, vel @ up / 30, (pos - LINE[i]) @ side / 10, fwd @ side, fwd @ road]
        for k in self.AHEAD:
            p = LINE[min(i + k, n - 1)] - pos
            x += [p @ left / 50, p @ fwd / 50]
        x += [float(self.prev[3]) - float(self.prev[2]), float(self.prev[0]), float(self.prev[1])]
        x += [t / 20000] + [f(2 * np.pi * t / q) for q in (1000, 250) for f in (np.sin, np.cos)]
        x += [(LINE[min(i + k, n - 1)][1] - pos[1]) / 20 for k in self.AHEAD]
        return np.asarray(x, np.float32)

    def think(self, x):
        return np.append(np.tanh(np.append(np.asarray(x, np.float64), 1.0) @ self.w1), 1.0) @ self.w2 > 0

    def keys(self, s, t):
        k = tuple(bool(v) for v in self.think(self.sense(s, t)))
        self.prev = (True, False, False, False) if t == 0 else k         # it always launches holding forward
        return self.prev

    def progress(self):
        return self.idx


# ------------------------------------------------------------------ Part 2: 2,504,912 numbers, 100 decisions a second
class Part2:
    name, every_ms, best = "Part 2 AI", 10, 18180
    CELLS, PARTS, CHOICES, NONE = 1024, 16, 12, 3

    def __init__(self):
        sys.path.insert(0, str(HERE / "training_code" / "part2"))
        from car import Car                                      # reads the car out of the game
        from track import ACTIONS, N_IN, N_PREV, Track           # what the AI senses
        self.Car, self.ACTIONS, self.N_PREV, self.T = Car, ACTIONS, N_PREV, Track(LINE)
        w = np.load(HERE / "brains" / "part2_18.18.npy").astype(np.float32)
        self.size, i, c = w.size, 0, self.CELLS
        out = (self.CHOICES + 1) * self.PARTS
        shapes = [(c, N_IN), (c,), (c, c), (c,), (c, c), (c,)] + [(c,)] * 6 + [(out, c), (out,)]
        p = []
        for s in shapes:
            n = int(np.prod(s)); p.append(w[i:i + n].reshape(s).copy()); i += n
        assert i == w.size, "the brain file is damaged"
        self.fc, self.norm, self.out = list(zip(p[0:6:2], p[1:6:2])), list(zip(p[6:12:2], p[7:12:2])), p[12:]

    def start(self):
        self.idx, self.p, self.used = 0, 0.0, []

    def values(self, core, look):
        x = np.concatenate([core, look, np.ones(1, np.float32)])
        for (w, b), (g, c) in zip(self.fc, self.norm):
            x = w @ x + b
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * g + c
            x = np.where(x > 0, x, x * np.float32(0.01))
        o = (self.out[0] @ x + self.out[1]).reshape(self.CHOICES + 1, self.PARTS).mean(1)
        return o[0] + o[1:] - o[1:].mean()

    def keys(self, s, t):
        car = self.Car(s.data)
        self.idx, p = self.T.locate(car.pos, self.idx)
        self.p = max(self.p, min(p, self.p + 8))
        u = self.used[::-1][4::5][:self.N_PREV][::-1]            # its own keys 0.05, 0.10, 0.15 and 0.20 s ago
        core, look = self.T.sense(car, self.idx, p, ([self.NONE] * self.N_PREV + u)[-self.N_PREV:])
        a = int(self.values(core, look).argmax())
        self.used.append(a)
        return tuple(bool(k) for k in self.ACTIONS[a])

    def progress(self):
        return int(self.p)


# ------------------------------------------------------------------ talking to the game
def game_slot():
    """The connection the game opened (TMInterface0, 1, 2...), or None if it isn't running."""
    k = ctypes.windll.kernel32
    k.OpenFileMappingW.restype = ctypes.c_void_p
    for i in range(8):
        h = k.OpenFileMappingW(0x0004, False, f"TMInterface{i}")
        if h:
            k.CloseHandle(ctypes.c_void_p(h))
            return f"TMInterface{i}"
    return None


def drive(ai, laps, speed):
    from tminterface.client import Client
    from tminterface.interface import MessageType, TMInterface

    class Link(TMInterface):
        """The game's first message can overwrite its "OK", and then the library waits forever. Here it counts as the OK."""
        def _wait_for_server_response(self, clear=True):
            if self.mfile is None:
                return
            while True:
                self.mfile.seek(0)
                v = self._read_int32()
                if v == MessageType.S_RESPONSE | 0xFF00:
                    if clear:
                        self._clear_buffer()
                    return
                if not self.registered and v & 0xFF00 and (v & 0xFF) == MessageType.S_ON_REGISTERED:
                    return
                time.sleep(0)

    class Game(Client):
        def __init__(self):
            super().__init__()
            self.mode, self.home, self.sent, self.done, self.stop, self.steps, self.jumping = "new", None, None, 0, False, 0, False

        def press(self, i, keys):
            if keys != self.sent:
                i.set_input_state(sim_clear_buffer=False, **dict(zip(KEYS, keys)))
                self.sent = keys

        def go_home(self, i):
            self.jumping = True
            try:
                i.rewind_to_state(self.home)
            finally:
                self.jumping = False

        def on_run_step(self, i, t):
            self.steps += 1
            try:
                self.step(i, t)
            except Exception:
                import traceback
                traceback.print_exc()
                self.mode, self.stop = "off", True

        def step(self, i, t):
            if self.mode == "off":
                return
            if self.mode == "new":                               # always a normal restart, so every lap is the same
                self.mode = "wait"
                i.set_speed(1)
                return i.give_up()
            if self.mode == "wait":
                if t < 0:
                    self.sent = None
                    return self.press(i, NO_KEYS)
                if t != 0:
                    return
                if self.home is None:
                    self.home = i.get_simulation_state()
                if self.done >= laps:
                    self.mode, self.stop = "off", True
                    return
                self.go_home(i)
                i.clear_event_buffer()
                ai.start()
                self.sent, self.mode = None, "drive"
                self.press(i, ai.keys(self.home, 0))
                return i.set_speed(speed)
            if self.mode == "drive" and t > 0 and t % ai.every_ms == 0:
                s = i.get_simulation_state()
                self.press(i, ai.keys(s, t))
                if t > 30000 or s.position[1] < LINE[:, 1].min() - 5:
                    self.over(None)

        def on_checkpoint_count_changed(self, i, current, target):
            if self.jumping or current != target or self.home is None:
                return
            ms = i.get_simulation_state().race_time if self.mode == "drive" else None
            self.go_home(i)                                      # skips the finish screen
            if self.mode == "drive":
                self.over(ms)

        def over(self, ms):
            self.done, self.mode = self.done + 1, "new"
            print(f"Lap {self.done}: " + (f"{ms / 1000:.2f}" if ms else f"didn't finish (reached {ai.progress()} m of {len(LINE)})"), flush=True)

    print(f"{ai.name}, {ai.size:,} numbers. Its best lap: {ai.best / 1000:.2f}")
    slot = game_slot()
    if slot is None:
        print("Waiting for the game. Open TrackMania through TMInterface 1.4.3 and load A03-Race...", flush=True)
    while slot is None:
        time.sleep(1)
        slot = game_slot()
    game, link = Game(), Link(slot)
    link.register(game)
    print("Found the game. Watch it drive! (Ctrl+C stops it)", flush=True)
    told = False
    try:
        t0 = time.time()
        while not game.stop:
            time.sleep(0.1)
            if not told and game.steps == 0 and time.time() - t0 > 10:
                print("The game is open but no race is running. Load A03-Race and start driving it.", flush=True)
                told = True
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


def test():
    """Both brains load and pick keys. No game needed."""
    a, b = Part1(), Part2()
    a.start(), b.start()
    assert (a.size, b.size) == (2372, 2504912)
    a.think(np.zeros(32))
    t = time.perf_counter()
    for _ in range(100):
        v = b.values(np.zeros(60, np.float32), np.zeros(120, np.float32))
    ms = (time.perf_counter() - t) * 10
    assert np.isfinite(v).all()
    print(f"Part 1 AI: {a.size:,} numbers, OK\nPart 2 AI: {b.size:,} numbers, OK, {ms:.2f} ms per decision")
    if ms > 8:
        print("Your PC is slow at this, so the Part 2 AI may make the game run slower than normal. The lap time stays right.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Watch the AIs drive A03-Race.")
    p.add_argument("which", choices=("part1", "part2", "test"))
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--speed", type=float, default=1.0)
    o = p.parse_args()
    if o.which == "test":
        test()
    else:
        drive(Part1() if o.which == "part1" else Part2(), o.laps, o.speed)
