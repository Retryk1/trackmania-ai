"""A pretend Trackmania with the same connection, for testing without the game. The car is a simple
one: it speeds up, steers, slides a bit, and falls off if it leaves a 24 m wide road."""
import numpy as np
from types import SimpleNamespace

from car import DYNA, MOBIL, RT, STATE, WHEEL, WHEELS
from track import Track

BLANK = bytearray(6900)


class Toy:
    def __init__(self, client, track=None):
        self.c, self.T = client, track or Track()
        self.give, self.keys, self.calls, self.finished = False, dict.fromkeys(("accelerate", "brake", "left", "right"), False), 0, 0
        self.stale_errors = 0

    # what the AI's side can call
    def set_speed(self, s): pass
    def clear_event_buffer(self): pass
    def execute_command(self, c): pass
    def set_input_state(self, sim_clear_buffer=True, **k): self.keys.update(k)
    def give_up(self): self.give = True

    def get_simulation_state(self):
        fwd = np.array([np.sin(self.yaw), 0, np.cos(self.yaw)]); up = np.array([0, 1.0, 0]); left = np.cross(up, fwd)
        d = bytearray(BLANK)
        f = lambda o, v: d.__setitem__(slice(o, o + 4 * len(v)), np.asarray(v, "<f4").tobytes())
        f(STATE + 16, np.stack([left, up, fwd], 1).ravel()); f(STATE + 52, self.pos); f(STATE + 64, self.vel); f(STATE + 88, [0, self.spin, 0])
        f(MOBIL + 1464, [4000.0])
        for i in range(4):
            d[WHEELS + i * WHEEL + RT + 112] = 1
        return SimpleNamespace(data=bytes(d), race_time=self.t, snap=(self.t, self.pos.copy(), self.vel.copy(), self.yaw, self.spin, dict(self.keys), self.idx))

    def rewind_to_state(self, s):
        self.t, p, v, self.yaw, self.spin, k, self.idx = s.snap
        self.pos, self.vel, self.keys = p.copy(), v.copy(), dict(k)
        self.done = False
        self.c.on_checkpoint_count_changed(self, 0, 1)

    def reset(self):
        t = self.T.tan[0]
        self.t, self.pos, self.vel, self.yaw, self.spin, self.idx = -50, self.T.line[0].copy(), np.zeros(3), float(np.arctan2(t[0], t[2])), 0.0, 0
        self.keys = dict.fromkeys(self.keys, False); self.done = False

    def physics(self, dt=0.01):
        fwd = np.array([np.sin(self.yaw), 0, np.cos(self.yaw)])
        v, k = float(self.vel @ fwd), self.keys
        side = self.vel - v * fwd; side[1] = 0
        steer = float(k["left"]) - float(k["right"])
        self.spin = 0.8 * self.spin + 0.2 * steer * 1.6 * min(v / 12, 1) / (1 + v / 90)
        self.yaw += self.spin * dt
        v += (22 * k["accelerate"] * (1 - v / 95) - 35 * k["brake"] * (v > 0) - 0.02 * v) * dt
        side *= 1 - 5 * dt
        fwd2 = np.array([np.sin(self.yaw), 0, np.cos(self.yaw)])
        old = self.vel - side; keep = old - (old @ fwd2) * fwd2
        self.vel = max(v, 0) * fwd2 + side + 0.5 * keep; self.vel[1] = 0
        self.pos = self.pos + self.vel * dt
        self.idx, self.p = self.T.locate(np.array([self.pos[0], self.T.line[self.idx][1], self.pos[2]]), self.idx)
        off = self.pos - self.T.line[self.idx]
        on = np.hypot(off[0], off[2]) < 12
        self.pos[1] = self.T.line[self.idx][1] if on else self.pos[1] - 40 * dt

    def run(self, steps, halt=lambda: False):
        self.reset(); c = self.c
        for _ in range(steps):
            if halt():
                return
            c.on_run_step(self, self.t); self.calls += 1
            if self.give:
                self.give = False; self.reset(); continue
            if self.t >= 0:
                self.physics()
            self.t += 10
            if not self.done and self.idx >= len(self.T.line) - 2 and self.p >= self.T.length - 0.5:
                self.done = True; self.finished += 1
                c.on_checkpoint_count_changed(self, 1, 1)
            if self.give:
                self.give = False; self.reset()
