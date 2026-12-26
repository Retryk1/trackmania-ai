"""Step 1: you drive A03 once, cleanly, to the finish.

Only the car's PATH is saved, turned into a center line with a point every
meter. The AI uses it to measure how far along the track it got and where the
road goes next. Your key presses are NOT saved and the AI never sees them.
"""
import json
import sys

import numpy as np
from tminterface.client import Client, run_client

from common import DATA, LINE_FILE, resample


class LineRecorder(Client):
    def __init__(self):
        super().__init__()
        self.path = []

    def on_registered(self, iface):
        iface.set_speed(1)
        iface.log("Drive A03 to the finish. Restarting is fine: only the run that finishes counts.")
        print("Connected. Drive A03 to the finish (restart as often as you like).", flush=True)

    def on_run_step(self, iface, t):
        if t < 0:
            self.path = []          # a restart wipes the half-finished run
            return
        if t % 10 == 0:
            s = iface.get_simulation_state()
            self.path.append(list(s.position))
            v = np.asarray(s.velocity)
            if np.linalg.norm(v) > 15:     # check which axis of the car points forward
                m = np.asarray(s.rotation_matrix, dtype=np.float64).reshape(3, 3)
                u = v / np.linalg.norm(v)
                self.axis_check = getattr(self, "axis_check", [])
                self.axis_check.append([m[:, k] @ u for k in range(3)] + [m[k, :] @ u for k in range(3)])

    def on_checkpoint_count_changed(self, iface, current, target):
        if current != target:
            return
        finish_ms = iface.get_simulation_state().race_time
        line = resample(self.path)
        DATA.mkdir(parents=True, exist_ok=True)
        np.save(LINE_FILE, line)
        (DATA / "line.json").write_text(json.dumps({"finish_ms": finish_ms, "points": len(line),
                                                    "length_m": len(line)}))
        print(f"Saved the track line: {len(line)} meters long (your run: {finish_ms / 1000:.2f}s).", flush=True)
        iface.log(f"Track line saved: {len(line)} m")
        if getattr(self, "axis_check", None):
            print("axis check (cols 0-2, rows 0-2):", np.round(np.mean(self.axis_check, axis=0), 2), flush=True)
        iface.close()


if __name__ == "__main__":
    run_client(LineRecorder(), sys.argv[1] if len(sys.argv) > 1 else "TMInterface0")
