"""The clip run + the AI's own drive from a practice start on it = one full run. Plays each from a proper restart to see if it's real.
Training must be stopped.   python join.py FIRST_RUN MAX_MS [START_BEFORE_M]"""
import glob, json, sys, time, numpy as np
from types import SimpleNamespace as NS
from config import ROOT
sys.path.append(str(ROOT / "tmai"))
from clip import Clip
from train import TMInterface, game_slot, release
D = ROOT / "runs/a03_part2"; first, top = int(sys.argv[1]), int(sys.argv[2]); demo = np.load(D / "clip/found.npy")
R = {e["run"]: e for e in map(json.loads, open(D / "runs.jsonl")) if e["run"] >= first and e["ms"] and e["ms"] <= top and 0 < e["start_m"] < (int(sys.argv[3]) if len(sys.argv) > 3 else 9999)}
src = []
for f in sorted(glob.glob(str(D / "paths/*.npz"))):
    if int(f[-11:-4]) < first - 200: continue
    z = np.load(f); a = 0
    for r, n in zip(z["run"], z["n"]):
        act = z["act"][a:a + n]; a += n
        if int(r) in R:
            ms = R[int(r)]["ms"]; k = ms // 50 + 1 - n             # which 0.05 s of the clip run it started from
            src.append((ms, int(r), R[int(r)]["start_m"], np.concatenate([demo[:5 * k], np.repeat(act, 5)])))
src = sorted(src, key=lambda x: x[:2])[:12]; print(len(src), "to check")
v = NS(connected=True, train_s=0.0, speed=40, applied_speed=None, keys_now=(), est=1e9, finishes=[], best_ms=10**9, tried=0)
b = Clip([], view=v); b.todo = [(f"run {r} from {m} m", x, ms) for ms, r, m, x in src]; good = []
old = b.finish
def finish(ms):
    s = b.src
    if b.mode == "drive" and ms == s[2]: good.append((ms, s[0], np.array(b.used, np.uint8)))
    old(ms)
    if not b.todo: b.stop = True
b.finish = finish
k = TMInterface(game_slot()); k.register(b); t = time.time()
while not b.idle and time.time() - t < 80:
    if not b.todo and b.mode != "drive" and b.src: b.stop = True
    time.sleep(.02)
release(k); print("parked" if b.idle else "NOT PARKED", len(good), "replay exactly")
(D / "joined").mkdir(exist_ok=True)
if (D / "clip/found_ms.txt").exists():                            # the start of the lap is the AI's own too: these go on the graph
    f = D / "joined/finishes.jsonl"; have = {json.loads(l)["run"] for l in f.read_text().splitlines()} if f.exists() else set()
    with open(f, "a") as o:
        for ms, n, x in good:
            r = int(n.split()[1])
            if r not in have: o.write(json.dumps(dict(run=r, ms=int(ms), train_s=R[r]["train_s"], start_m=R[r]["start_m"], **(dict(mixed=True) if (D / "clip/mixed.txt").exists() else {}))) + "\n")   # mixed: part of the lap came from brute force
for ms, n, x in good: np.save(D / "joined" / f"{ms / 1000:06.2f}s_{n.replace(' ', '_')}.npy", x)
