"""Start training: python train.py   (add --fresh to wipe and start from zero,
--brain once to switch from breeding to the new brain; it stays on after that)"""
import shutil
import sys
import time
import tkinter as tk

from tminterface.interface import MessageType
from tminterface.interface import TMInterface as _TMInterface


class TMInterface(_TMInterface):
    """The library waits for the game's "OK" after connecting, but the game can send its first
    message so quickly that it overwrites that "OK" and the library then waits forever.
    Here, the game's first message also counts as the "OK"."""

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
                return                     # leave it in place: the main loop answers it next
            time.sleep(0)

import ctypes

_k32 = ctypes.windll.kernel32
_k32.OpenFileMappingW.restype = ctypes.c_void_p


def game_slot():
    """The connection slot the game opened (TMInterface0, 1, 2...), or None if the game isn't up.

    The game takes the first free slot. If an old connection of ours is still holding a slot
    (after the game crashed), the restarted game takes a different one, so we must look,
    not assume TMInterface0. Call it only while we hold no slot ourselves."""
    for i in range(8):
        h = _k32.OpenFileMappingW(0x0004, False, f"TMInterface{i}")
        if h:
            _k32.CloseHandle(ctypes.c_void_p(h))
            return f"TMInterface{i}"
    return None


def release(iface):
    """Disconnect AND let go of the slot. (The library's close() keeps holding the slot, so after
    a game crash the restarted game had to take a different one and we never found it.)"""
    if iface is None:
        return
    iface.close()
    time.sleep(0.2)                        # let its connection thread notice and stop
    if iface.mfile is not None:
        try:
            iface.mfile.close()
        except Exception:
            pass
        iface.mfile = None


def wait_for_game():
    slot = game_slot()
    if slot is None:
        print("Waiting for Trackmania (opened through TMInterface)... the windows open once it's up",
              flush=True)
        while slot is None:
            time.sleep(2)
            slot = game_slot()
    print(f"Found the game on {slot}", flush=True)
    return slot


from common import DATA, LINE_FILE, load_line
from panel import ControlPanel, FinishGraph
from trainer import Trainer


def main():
    sys.setswitchinterval(0.0005)          # the game connection never waits long behind the windows
    if not LINE_FILE.exists():
        sys.exit("No track line yet: run record_line.py and drive A03 once first.")
    fresh = "--fresh" in sys.argv
    if fresh and (DATA / "state.npz").exists():
        old = DATA.parent / f"a03_old_{time.strftime('%Y%m%d_%H%M%S')}"
        DATA.rename(old)                     # nothing is deleted: the old run is kept aside
        DATA.mkdir(parents=True)
        shutil.copy(old / "line.npy", LINE_FILE)
        print(f"Old run kept in {old}")

    trainer = Trainer(load_line(), fresh=fresh)
    if "--brain" in sys.argv and trainer.phase == "breeding":
        trainer.start_brain()              # breeding is over: the new brain takes the best car from here
        print(f"New brain switched on at generation {trainer.gen}", flush=True)
    print(f"Training with: {'the new brain' if trainer.phase == 'brain' else 'breeding'}", flush=True)
    link = {"iface": TMInterface(wait_for_game()), "steps": -1}
    link["iface"].register(trainer)

    root = tk.Tk()
    ControlPanel(root, trainer)
    FinishGraph(root, trainer)

    def watchdog():
        """If the game stops talking to us for 10 s, connect again."""
        lost = trainer.steps > 0 and trainer.steps == link["steps"] and not trainer.paused
        never = trainer.steps == 0          # our hello got lost: say it again
        if lost or never:
            print("No contact with the game for 10 s - reconnecting", flush=True)
            release(link["iface"])         # let go of the old slot first, then look for the game
            trainer.connected, trainer.steps, trainer.mode = False, 0, "restart"
            slot = game_slot()
            if slot is None:               # the game is closed or crashed: wait for it to come back
                print("The game is gone - waiting for it to be opened again", flush=True)
                trainer.status = "Waiting for the game - open A03 through TMInterface"
                link["iface"] = None
                root.after(2000, find_again)
                return
            link["iface"] = TMInterface(slot)
            link["iface"].register(trainer)
        link["steps"] = trainer.steps
        root.after(10000, watchdog)

    def find_again():
        slot = game_slot()
        if slot is None:
            root.after(2000, find_again)
            return
        print(f"Found the game again on {slot}", flush=True)
        link["iface"] = TMInterface(slot)
        link["iface"].register(trainer)
        link["steps"] = -1
        root.after(10000, watchdog)

    root.after(10000, watchdog)


    def close():
        trainer.save_state()
        release(link["iface"])
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    main()
