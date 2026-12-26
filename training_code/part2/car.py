"""Reads everything the AI needs about the car straight out of TMInterface's memory block.

The library unpacks one number at a time (slow at 75x speed); this reads them all at once.
Checked against the library itself: python car.py"""
import numpy as np

DYNA, MOBIL, WHEELS, WHEEL = 224, 1648, 3816, 764          # where each part starts, bytes per wheel
STATE = DYNA + 448                                         # the car body's current state
RT = 180                                                   # live data inside a wheel


class Car:
    """One moment of the car. fwd / left / up are its directions, vel and spin are in its own frame."""
    __slots__ = ("pos", "rot", "vel_w", "spin_w", "vel", "spin", "up", "rpm", "gear", "touch", "slide",
                 "damper", "material", "wall", "coast", "turn")

    def __init__(self, data):
        f = np.frombuffer(data, "<f4", 25, STATE + 16)
        self.rot = f[:9].reshape(3, 3).astype(np.float64)  # columns: left, up, forward
        self.pos, self.vel_w = f[9:12].astype(np.float64), f[12:15].astype(np.float64)
        self.spin_w = f[18:21].astype(np.float64)
        self.vel, self.spin, self.up = self.vel_w @ self.rot, self.spin_w @ self.rot, self.rot[:, 1]
        self.rpm = float(np.frombuffer(data, "<f4", 1, MOBIL + 1436 + 28)[0])
        self.gear = int(np.frombuffer(data, "<i4", 1, MOBIL + 1436 + 44)[0])
        self.wall = bool(np.frombuffer(data, "<i4", 1, MOBIL + 1500)[0])     # touching a wall
        self.turn = float(np.frombuffer(data, "<f4", 1, MOBIL + 1512)[0])
        self.coast = bool(np.frombuffer(data, "<i4", 1, MOBIL + 1548)[0])
        w = [WHEELS + i * WHEEL + RT for i in range(4)]
        self.damper = np.array([np.frombuffer(data, "<f4", 1, o)[0] for o in w])
        flags = np.array([np.frombuffer(data, "<i4", 3, o + 112) for o in w])
        self.touch, self.material, self.slide = flags[:, 0] != 0, flags[:, 1], flags[:, 2] != 0


def check():
    from tminterface.structs import SimStateData
    r = np.random.default_rng(0)
    raw = bytearray(r.uniform(-5, 5, SimStateData.min_size // 4 + 1).astype("<f4").tobytes()[:SimStateData.min_size])
    raw[0:12] = np.array([1, 1, 0xFFFF], "<i4").tobytes()
    s = SimStateData(bytes(raw))
    c = Car(bytes(raw))
    st, m = s.dyna.current_state, s.scene_mobil
    near = lambda a, b: np.allclose(np.asarray(a, float), np.asarray(b, float), equal_nan=True)
    ok = dict(rot=near(st.rotation.to_numpy(), c.rot), pos=near(list(st.position), c.pos), vel=near(list(st.linear_speed), c.vel_w),
              spin=near(list(st.angular_speed), c.spin_w), rpm=near(m.engine.actual_rpm, c.rpm), gear=m.engine.gear == c.gear,
              wall=bool(m.has_any_lateral_contact) == c.wall, turn=near(m.turning_rate, c.turn), coast=bool(m.is_freewheeling) == c.coast)
    for i in range(4):
        rt = s.simulation_wheels[i].real_time_state
        ok[f"wheel{i}"] = (near(rt.damper_absorb, c.damper[i]) and bool(rt.has_ground_contact) == bool(c.touch[i])
                           and rt.contact_material_id == c.material[i] and bool(rt.is_sliding) == bool(c.slide[i]))
    # the flags again with real zeros in them
    z = bytearray(raw); z[MOBIL + 1500:MOBIL + 1504] = z[MOBIL + 1548:MOBIL + 1552] = bytes(4)
    for i in (0, 2):
        o = WHEELS + i * WHEEL + RT + 112; z[o:o + 4] = z[o + 8:o + 12] = bytes(4)
    s2, c2 = SimStateData(bytes(z)), Car(bytes(z))
    ok["zeros"] = (not c2.wall and not c2.coast and not s2.scene_mobil.has_any_lateral_contact and not s2.scene_mobil.is_freewheeling
                   and [bool(s2.simulation_wheels[i].real_time_state.has_ground_contact) for i in range(4)] == c2.touch.tolist() == [False, True, False, True])
    print(ok, "ALL OK" if all(ok.values()) else "MISMATCH")
    import time
    t = time.perf_counter(); [Car(bytes(raw)) for _ in range(5000)]; print("microseconds per read:", round((time.perf_counter() - t) / 5000 * 1e6))


if __name__ == "__main__":
    check()
