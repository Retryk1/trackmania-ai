"""Start training:  python run.py            (carries on where it left off)
                    python run.py --toy 60   (pretend game for 60 seconds, no Trackmania needed)

Part 1's two windows open: the control panel and the finish graph. Closing the panel saves and stops."""
import json
import multiprocessing as mp
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

from config import CFG, ROOT

sys.path.append(str(ROOT / "tmai"))                              # Part 1's game link and target times


def main():
    import learner
    from actor import Actor
    from net import count
    from panel import ControlPanel, FinishGraph
    from track import Track
    sys.setswitchinterval(0.0005)
    toy = float(sys.argv[sys.argv.index("--toy") + 1]) if "--toy" in sys.argv else 0
    folder = ROOT / "runs" / ("part2_toy" if toy else "a03_part2")
    folder.mkdir(parents=True, exist_ok=True)
    conf, old = json.dumps(CFG), folder / "config.json"
    if not old.exists() or old.read_text() != conf:              # settings changes are never silent
        with open(folder / "config_changes.jsonl", "a") as f:
            f.write(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), cfg=CFG)) + "\n")
        old.write_text(conf)
    track, ctx = Track(), mp.get_context("spawn")
    queue, stop, box = ctx.Queue(), ctx.Event(), learner.Mailbox(ctx, count())
    brain = ctx.Process(target=learner.loop, args=(queue, box, stop, folder, track.length))
    brain.start()
    while box.v.value < 2 and brain.is_alive():
        time.sleep(0.1)
    actor = Actor(queue.put, box, folder, track)
    print(f"Brain ready: {count():,} numbers", flush=True)

    root = tk.Tk()
    ControlPanel(root, actor)
    FinishGraph(root, actor)
    link = dict(iface=None, steps=-1)
    if toy:
        from toy import Toy
        game = Toy(actor, track)
        threading.Thread(target=lambda: game.run(10**12, lambda: actor.idle), daemon=True).start()
        root.after(int(toy * 1000), lambda: close())
    else:
        from train import TMInterface, game_slot, release

        def look():
            """Finds the game, and connects again if it goes quiet for 10 s."""
            if link["iface"] is not None and actor.steps == link["steps"] and not actor.idle:
                print("No contact with the game for 10 s - reconnecting", flush=True)
                release(link["iface"]); link["iface"] = None
                actor.connected, actor.steps, actor.mode, actor.home = False, 0, "restart", None
                actor.starts.clear(); actor.splits.clear(); actor.reconnects += 1
            if link["iface"] is None:
                slot = game_slot()
                if slot is None:
                    return root.after(2000, look)
                print("Found the game on", slot, flush=True)
                link["iface"] = TMInterface(slot); link["iface"].register(actor)
            link["steps"] = actor.steps
            root.after(10000, look)
        print("Waiting for Trackmania (opened through TMInterface, on A03)...", flush=True)
        look()

    def close():
        """Stops on the start line, so no key is left held down."""
        actor.stop, actor.paused = True, False
        t = time.time()
        while not actor.idle and actor.connected and time.time() - t < 10:
            root.update(); time.sleep(0.02)
        if link["iface"] is not None:
            release(link["iface"])
        actor.flush(); stop.set()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)

    def alive():
        if not brain.is_alive():
            actor.paused, actor.status = True, "The learning half stopped - see the console"
        root.after(2000, alive)
    alive()
    root.mainloop()
    brain.join(180)
    if brain.is_alive():
        brain.terminate()
    print("Saved and stopped", flush=True)


if __name__ == "__main__":
    main()
