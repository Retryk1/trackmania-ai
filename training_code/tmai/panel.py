"""The control panel and the live finish-time graph (two separate windows)."""
import json
import tkinter as tk

from breeding import POPULATION
from common import DATA, TARGETS

BG, CARD, LINE = "#0b0b0b", "#191919", "#303030"
INK, INK2, AXIS = "#efefef", "#9c9c9c", "#474747"
BREEDING, BRAIN = "#338ced", "#e76624"         # dots: breeding AI, then the new brain
BIG = "#df5fb6"                                 # ...then the bigger brain (purple; checked colorblind-safe)
SPLIT = "#36a465"                               # ...then split times (green; checked against all three)
ULTRA = "#d4a72c"                               # ...then the ultra brain (gold DIAMONDS: no 5th color
                                                #  passes every check next to orange, so the shape differs)
DOT = {"breeding": BREEDING, "brain": BRAIN, "big brain": BIG, "split times": SPLIT, "ultra brain": ULTRA}
KEY_ON, KEY_OFF = "#0aac23", "#262626"
FONT = "Segoe UI"
SPEEDS = (1, 10, 25, 50, 75)      # no 100x: at 100x the game stops being exact (same keys, different run)


def clock(s):
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


class ControlPanel:
    def __init__(self, root, trainer):
        self.t = trainer
        root.title("Trackmania AI - Control panel")
        root.configure(bg=BG)
        root.geometry("560x640")
        self.root = root

        self.banner = tk.Label(root, text="", bg=BG, fg="#0b0b0b", font=(FONT, 12, "bold"), wraplength=520)
        self.banner.pack(fill="x", padx=16, pady=(12, 0))

        stats = tk.Frame(root, bg=CARD)
        stats.pack(fill="x", padx=16, pady=12)
        self.vals = {}
        for i, name in enumerate(("Generation", "Car", "Training time", "Attempts", "Best time", "Farthest")):
            cell = tk.Frame(stats, bg=CARD)
            cell.grid(row=i // 3, column=i % 3, sticky="w", padx=14, pady=10)
            tk.Label(cell, text=name, bg=CARD, fg=INK2, font=(FONT, 10)).pack(anchor="w")
            v = tk.Label(cell, text="-", bg=CARD, fg=INK, font=(FONT, 20, "bold"))
            v.pack(anchor="w")
            self.vals[name] = v
        for c in range(3):
            stats.columnconfigure(c, weight=1)

        goals = tk.Frame(root, bg=CARD)
        goals.pack(fill="x", padx=16)
        self.goals = {}
        for name, sec in TARGETS.items():
            row = tk.Frame(goals, bg=CARD)
            row.pack(fill="x", padx=14, pady=4)
            tk.Label(row, text=f"{name}", bg=CARD, fg=INK, font=(FONT, 12), width=14, anchor="w").pack(side="left")
            tk.Label(row, text=f"{sec:.2f}", bg=CARD, fg=INK2, font=(FONT, 12)).pack(side="left")
            mark = tk.Label(row, text="not yet", bg=CARD, fg=INK2, font=(FONT, 12, "bold"))
            mark.pack(side="right")
            self.goals[name] = mark

        speed = tk.Frame(root, bg=BG)
        speed.pack(fill="x", padx=16, pady=(14, 4))
        tk.Label(speed, text="Speed", bg=BG, fg=INK2, font=(FONT, 10)).pack(side="left", padx=(0, 8))
        self.speed_btns = {}
        for s in SPEEDS:
            b = tk.Button(speed, text=f"{s}x", width=5, relief="flat", font=(FONT, 11, "bold"),
                          command=lambda s=s: self.set_speed(s))
            b.pack(side="left", padx=2)
            self.speed_btns[s] = b

        acts = tk.Frame(root, bg=BG)
        acts.pack(fill="x", padx=16, pady=8)
        self.pause_btn = self._button(acts, "Pause", self.toggle_pause)
        self._button(acts, "Watch best run (1x)", self.watch)
        self._button(acts, "Save now", self.save)

        self.keys = tk.Canvas(root, width=220, height=150, bg=BG, highlightthickness=0)
        self.keys.pack(pady=8)
        self.key_boxes = {}
        for name, (x, y, arrow) in {"accelerate": (75, 5, "↑"), "left": (5, 78, "←"),
                                    "brake": (75, 78, "↓"), "right": (145, 78, "→")}.items():
            box = self.keys.create_rectangle(x, y, x + 66, y + 66, fill=KEY_OFF, outline="")
            self.keys.create_text(x + 33, y + 33, text=arrow, fill=INK, font=(FONT, 26, "bold"))
            self.key_boxes[name] = box

        self.status = tk.Label(root, text="", bg=BG, fg=INK2, font=(FONT, 11))
        self.status.pack(pady=(4, 12))
        self.refresh()

    def _button(self, parent, text, cmd):
        b = tk.Button(parent, text=text, command=cmd, relief="flat", bg=CARD, fg=INK,
                      activebackground=LINE, activeforeground=INK, font=(FONT, 11), padx=12, pady=6)
        b.pack(side="left", padx=(0, 8))
        return b

    def set_speed(self, s):
        self.t.speed = s

    def toggle_pause(self):
        self.t.paused = not self.t.paused

    def watch(self):
        self.t.watch_request = True

    def save(self):
        self.t.save_request = True

    def refresh(self):
        t = self.t
        self.vals["Generation"].config(text=str(t.gen))
        self.vals["Car"].config(text=f"{t.car_i + 1}/{t.group_size}")
        self.vals["Training time"].config(text=clock(t.train_s))
        self.vals["Attempts"].config(text=f"{t.attempts:,}")
        self.vals["Best time"].config(text=f"{t.best_time / 1000:.2f}s" if t.best_time else "no finish")
        self.vals["Farthest"].config(text=f"{t.best_progress} / {t.n} m")
        for name, sec in TARGETS.items():
            beaten = t.best_time is not None and t.best_time / 1000 < sec
            self.goals[name].config(text="✔ beaten" if beaten else "not yet", fg="#53c556" if beaten else INK2)
        for s, b in self.speed_btns.items():
            on = s == t.speed
            b.config(bg=INK if on else CARD, fg=BG if on else INK, activebackground=LINE)
        self.pause_btn.config(text="Resume" if t.paused else "Pause")
        names = ("accelerate", "brake", "left", "right")
        for name, on in zip(names, t.keys_now):
            self.keys.itemconfig(self.key_boxes[name], fill=KEY_ON if on else KEY_OFF)
        if t.flat_alert:
            self.banner.config(text="⚠ The best time has been flat for 30 minutes of training. "
                                    "Time to decide on the new brain.", bg="#fbb315")
        else:
            self.banner.config(text="", bg=BG)
        self.status.config(text=t.status if t.connected else "Waiting for the game... (start it with TMInterface)")
        self.ticks = getattr(self, "ticks", 0) + 1
        if self.ticks % 20 == 0:          # every 2 s: a small status file
            (DATA / "status.json").write_text(json.dumps(dict(
                gen=t.gen, car=t.car_i + 1, attempts=t.attempts, train_s=round(t.train_s, 1),
                best_ms=t.best_time, farthest_m=t.best_progress, speed=t.speed, applied=t.applied_speed,
                paused=t.paused, mode=t.mode, status=t.status, flat_alert=t.flat_alert,
                steps=t.steps, restarts=t.restarts)))
        self.root.after(100, self.refresh)


class FinishGraph:
    """X: training time. Y: finish time (lower is faster). Every finish is a dot."""
    PAD_L, PAD_R, PAD_T, PAD_B = 70, 140, 50, 50

    def __init__(self, root, trainer):
        self.t = trainer
        self.win = tk.Toplevel(root)
        self.win.title("Trackmania AI - Finish times")
        self.win.configure(bg=CARD)
        self.win.geometry("1100x620")
        self.c = tk.Canvas(self.win, bg=CARD, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.c.bind("<Motion>", self.hover)
        self.c.bind("<Leave>", lambda e: self.c.delete("tip"))
        self.points = []
        self.drawn = None
        self.refresh()

    def scales(self, w, h, fin):
        x_max = max(self.t.train_s, 60)
        times = [f["ms"] / 1000 for f in fin] + list(TARGETS.values())
        y_lo, y_hi = min(times) - 0.2, max(times) + 0.2
        sx = lambda s: self.PAD_L + s / x_max * (w - self.PAD_L - self.PAD_R)
        sy = lambda v: h - self.PAD_B - (v - y_lo) / (y_hi - y_lo) * (h - self.PAD_T - self.PAD_B)
        return sx, sy, x_max, y_lo, y_hi

    def refresh(self):
        fin = list(self.t.finishes)
        w, h = self.c.winfo_width(), self.c.winfo_height()
        key = (len(fin), w, h, int(self.t.train_s // 5))
        if key != self.drawn and w > 300:
            self.drawn = key
            self.draw(fin, w, h)
        self.win.after(500, self.refresh)

    def draw(self, fin, w, h):
        c = self.c
        c.delete("all")
        c.create_text(self.PAD_L, 22, text="Finish time vs training time", anchor="w", fill=INK, font=(FONT, 15, "bold"))
        c.create_text(w - self.PAD_R, 22, text="higher = slower", anchor="e", fill=INK2, font=(FONT, 10))
        sx, sy, x_max, y_lo, y_hi = self.scales(w, h, fin)
        bottom, right = h - self.PAD_B, w - self.PAD_R

        step = max(0.05, round((y_hi - y_lo) / 6, 2))
        v = round(y_lo / step) * step
        while v <= y_hi:
            if v >= y_lo:
                c.create_line(self.PAD_L, sy(v), right, sy(v), fill=LINE)
                c.create_text(self.PAD_L - 8, sy(v), text=f"{v:.2f}s", anchor="e", fill=INK2, font=(FONT, 9))
            v += step
        for k in range(6):
            s = x_max * k / 5
            c.create_text(sx(s), bottom + 16, text=clock(s), fill=INK2, font=(FONT, 9))
        c.create_line(self.PAD_L, bottom, right, bottom, fill=AXIS)
        c.create_text((self.PAD_L + right) / 2, h - 12, text="training time (h:mm:ss)", fill=INK2, font=(FONT, 9))

        for name, sec in TARGETS.items():
            y = sy(sec)
            c.create_line(self.PAD_L, y, right, y, fill=INK2, dash=(4, 4))
            c.create_text(right + 8, y, text=f"{name} {sec:.2f}", anchor="w", fill=INK, font=(FONT, 10))

        if not fin:
            c.create_text((self.PAD_L + right) / 2, (self.PAD_T + bottom) / 2, fill=INK2, font=(FONT, 13),
                          text=f"No finishes yet - farthest so far: {self.t.best_progress} of {self.t.n} m")
            self.points = []
            return

        best, line = None, []
        for f in fin:
            if best is None or f["ms"] < best:
                if best is not None:
                    line.append((sx(f["train_s"]), sy(best / 1000)))
                best = f["ms"]
                line.append((sx(f["train_s"]), sy(best / 1000)))
        line.append((sx(self.t.train_s), sy(best / 1000)))
        self.points = []
        for f in self.dots(fin):
            x, y = sx(f["train_s"]), sy(f["ms"] / 1000)
            col = DOT.get(f["brain"], BRAIN)
            if f["brain"] == "ultra brain":
                c.create_polygon(x, y - 6, x + 6, y, x, y + 6, x - 6, y, fill=col, outline=CARD, width=2)
            else:
                c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=col, outline=CARD, width=2)
            self.points.append((x, y, f))
        if len(line) > 1:
            c.create_line(*[v for p in line for v in p], fill=INK, width=2)
        c.create_text(line[-1][0] + 6, line[-1][1] - 10, text=f"best {best / 1000:.2f}s", anchor="e",
                      fill=INK, font=(FONT, 10, "bold"))

        lx = self.PAD_L + 10
        for label, col in (("Breeding AI", BREEDING), ("New brain", BRAIN), ("Bigger brain", BIG),
                           ("Split times", SPLIT), ("Ultra brain", ULTRA)):
            if col == ULTRA:
                c.create_polygon(lx + 4, 38, lx + 9, 44, lx + 4, 50, lx - 1, 44, fill=col, outline="")
            else:
                c.create_oval(lx, 40, lx + 8, 48, fill=col, outline="")
            c.create_text(lx + 14, 44, text=label, anchor="w", fill=INK2, font=(FONT, 9))
            lx += 110

    MAX_DOTS, COMPACT_TO = 5000, 2000

    def dots(self, fin):
        """At most 5,000 dots on screen: once there would be more, the older finishes are squeezed
        into 2,000 dots, each the average of a run of neighbouring finishes of the same AI.
        The white best-time line still uses every single finish."""
        if not hasattr(self, "compact"):
            self.compact, self.compacted_upto = [], 0
        if len(self.compact) + len(fin) - self.compacted_upto > self.MAX_DOTS:
            size = -(-len(fin) // self.COMPACT_TO)          # finishes per dot, rounded up
            self.compact, group = [], []
            for f in fin + [None]:
                if group and (f is None or len(group) == size or f["brain"] != group[0]["brain"]):
                    ms = [g["ms"] for g in group]
                    self.compact.append(dict(train_s=sum(g["train_s"] for g in group) / len(group),
                                             ms=sum(ms) / len(ms), best=min(ms), n=len(group),
                                             brain=group[0]["brain"]))
                    group = []
                if f is not None:
                    group.append(f)
            self.compacted_upto = len(fin)
        return self.compact + fin[self.compacted_upto:]

    def hover(self, e):
        self.c.delete("tip")
        if not self.points:
            return
        x, y, f = min(self.points, key=lambda p: (p[0] - e.x) ** 2 + (p[1] - e.y) ** 2)
        if (x - e.x) ** 2 + (y - e.y) ** 2 > 15 ** 2:
            return
        if "n" in f:
            text = (f"average {f['ms'] / 1000:.2f}s of {f['n']} finishes (best {f['best'] / 1000:.2f}s)"
                    f"  -  {clock(f['train_s'])} in")
        else:
            text = f"{f['ms'] / 1000:.2f}s  -  gen {f['gen']}, car {f['car'] + 1}  -  {clock(f['train_s'])} in"
        tip = self.c.create_text(x + 12, y - 12, text=text, anchor="sw", fill=INK, font=(FONT, 10), tags="tip")
        x0, y0, x1, y1 = self.c.bbox(tip)
        self.c.tag_lower(self.c.create_rectangle(x0 - 6, y0 - 4, x1 + 6, y1 + 4, fill=BG, outline=LINE, tags="tip"), tip)
