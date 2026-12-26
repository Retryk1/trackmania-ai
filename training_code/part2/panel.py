"""Part 1's control panel and finish graph, driving the Part 2 brain. Same layout, same speed buttons."""
import json
import tkinter as tk

from common import TARGETS

BG, CARD, LINE = "#0b0b0b", "#191919", "#303030"
INK, INK2, AXIS = "#efefef", "#9c9c9c", "#474747"
DOT = {"trying things": "#338ced", "best guess": "#e76624",      # Part 1's blue and orange
       "ride the edge": "#3ddc6e", "let off the gas": "#ffd60a", "crazy moves": "#ff5fd2",   # viewers' ideas
       "brute force": "#7df5f0",                                   # brute.py: tries key changes on the hill
       "stitched laps": "#b18cff"}                                # the AI's own keys, joined from several tries, replayed from the start line
ORDER = {k: i for i, k in enumerate(DOT)}
KEY_ON, KEY_OFF = "#0aac23", "#262626"
FONT = "Segoe UI"
SPEEDS = (1, 10, 25, 40, 50, 75)      # no 100x: at 100x the game stops being exact (same keys, different run)


def clock(s):
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


class ControlPanel:
    def __init__(self, root, trainer):
        self.t = trainer
        root.title("Trackmania AI - Control panel")
        root.configure(bg=BG)
        root.geometry("560x690")
        self.root = root

        self.banner = tk.Label(root, text="", bg=BG, fg="#0b0b0b", font=(FONT, 12, "bold"), wraplength=520)
        self.banner.pack(fill="x", padx=16, pady=(12, 0))

        stats = tk.Frame(root, bg=CARD)
        stats.pack(fill="x", padx=16, pady=12)
        self.vals = {}
        for i, name in enumerate(("Round", "Car", "Training time", "Attempts", "Best time", "Farthest")):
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
        self.vals["Round"].config(text=str(t.gen))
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
                                    "Worth a look.", bg="#fbb315")
        else:
            self.banner.config(text="", bg=BG)
        self.status.config(text=t.status if t.connected else "Waiting for the game... (start it with TMInterface)")
        self.ticks = getattr(self, "ticks", 0) + 1
        if self.ticks % 20 == 0:          # every 2 s: a small status file
            (t.folder / "status.json").write_text(json.dumps(dict(
                gen=t.gen, car=t.car_i + 1, attempts=t.attempts, train_s=round(t.train_s, 1),
                best_ms=t.best_time, farthest_m=t.best_progress, speed=t.speed, applied=t.applied_speed,
                paused=t.paused, mode=t.mode, status=t.status, flat_alert=t.flat_alert,
                steps=t.steps, restarts=t.restarts, moments=t.box.seen.value, reconnects=t.reconnects)))
        self.root.after(100, self.refresh)


class FinishGraph:
    """X: training time. Y: finish time (lower is faster). Every finish is a dot."""
    PAD_L, PAD_R, PAD_T, PAD_B = 70, 140, 65, 50
    TOP = 26.0                                              # seconds; slower finishes (only early on: runs now stop at 25 s) sit on the top edge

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
        y_lo, y_hi = min(times) - 0.2, min(max(times) + 0.2, self.TOP)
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

        low = 0
        for name, sec in sorted(TARGETS.items(), key=lambda x: -x[1]):
            y = sy(sec)
            low = max(y - 6, low + 15)                           # names never on top of each other
            c.create_line(self.PAD_L, y, right, y, fill=INK2, dash=(4, 4))
            c.create_text(right + 12, low, text=f"{name} {sec:.2f}", anchor="w", fill=INK, font=(FONT, 10))

        if not fin:
            c.create_text((self.PAD_L + right) / 2, (self.PAD_T + bottom) / 2, fill=INK2, font=(FONT, 13),
                          text=f"No finishes yet - farthest so far: {self.t.best_progress} of {self.t.n} m")
            self.points = []
            return

        best, line, drops = None, [], []
        for f in sorted(fin, key=lambda f: f["train_s"]):              # brute force and stitched laps are loaded after the rest
            if best is None or f["ms"] < best:
                if best is not None:
                    line.append((sx(f["train_s"]), sy(best / 1000)))
                best = f["ms"]
                drops.append(f)
                line.append((sx(f["train_s"]), sy(best / 1000)))
        line.append((sx(self.t.train_s), sy(best / 1000)))
        self.points = []
        for f in sorted(self.dots(fin), key=lambda f: 99 if f["brain"] == "best guess" else 100 if f["brain"] == "stitched laps" else ORDER[f["brain"]]):   # best guess and stitched laps on top, so they show
            x, y = sx(f["train_s"]), sy(min(f["ms"] / 1000, self.TOP))
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=DOT[f["brain"]], outline=CARD, width=1)      # the thin dark outline
            self.points.append((x, y, f))
        if len(line) > 1:
            c.create_line(*[v for p in line for v in p], fill=INK, width=2)
        for f in drops:                                          # every new best: a white-ringed dot in the color of what made it
            x, y = sx(f["train_s"]), sy(f["ms"] / 1000)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=DOT[f["brain"]], outline=INK, width=1)
            self.points.append((x, y, dict(f, new_best=True)))
        c.create_text(line[-1][0] - 14, line[-1][1] + 13, text=f"best {best / 1000:.2f}s", anchor="e",
                      fill=INK, font=(FONT, 10, "bold"))

        lx = self.PAD_L + 10
        for label, col in DOT.items():
            c.create_oval(lx, 40, lx + 8, 48, fill=col, outline="")
            n = sum(f["brain"] == label for f in fin)
            b = c.create_text(lx + 14, 44, text=f"{label.capitalize()} ({n:,})", anchor="w", fill=INK, font=(FONT, 9))
            lx = c.bbox(b)[2] + 11
        c.create_oval(lx, 40, lx + 8, 48, fill="", outline=INK, width=1)
        c.create_text(lx + 14, 44, text="New best", anchor="w", fill=INK, font=(FONT, 9))

    MAX_DOTS = 4000

    def dots(self, fin):
        """At most about 4,000 dots on screen: each is the average of the same number of neighbouring finishes of one AI
        (1, 2, 4, 8 ... as the finishes add up), so a dot stays where it is once it's full. The white best-time line still
        uses every single finish."""
        size = 1
        while len(fin) / size > self.MAX_DOTS: size *= 2
        if getattr(self, "size", None) != size or len(fin) < self.upto:
            self.size, self.upto, self.full, self.rest = size, 0, [], {k: [] for k in DOT}
        for f in fin[self.upto:]:
            if size == 1 or f["brain"] == "stitched laps": self.full.append(f); continue       # few and important: never squeezed
            g = self.rest[f["brain"]]; g.append(f)
            if len(g) == size: self.full.append(self.mean(g)); self.rest[f["brain"]] = []
        self.upto = len(fin)
        return self.full + [self.mean(g) for g in self.rest.values() if len(g) > size // 4]

    @staticmethod
    def mean(g):
        ms = [f["ms"] for f in g]
        return dict(train_s=sum(f["train_s"] for f in g) / len(g), ms=sum(ms) / len(ms), best=min(ms), n=len(g), brain=g[0]["brain"])

    def hover(self, e):
        self.c.delete("tip")
        if not self.points:
            return
        far = lambda p: (p[0] - e.x) ** 2 + (p[1] - e.y) ** 2
        big = [p for p in self.points if p[2].get("new_best") and far(p) <= 64]      # big dots win when the mouse is on them
        x, y, f = min(big or self.points, key=far)
        if (x - e.x) ** 2 + (y - e.y) ** 2 > 15 ** 2:
            return
        if "n" in f:
            text = (f"average {f['ms'] / 1000:.2f}s of {f['n']} finishes (best {f['best'] / 1000:.2f}s)"
                    f"  -  {clock(f['train_s'])} in")
        elif f["brain"] == "brute force":
            text = f"{f['ms'] / 1000:.2f}s  -  brute force, try {f['try']:,}  -  {clock(f['train_s'])} in"
        elif f["brain"] == "stitched laps":
            text = f"{f['ms'] / 1000:.2f}s  -  stitched from several of the AI's tries, replayed from the start  -  {clock(f['train_s'])} in"
        else:
            text = f"{f['ms'] / 1000:.2f}s  -  {f['brain']}, round {f['gen']}, car {f['car'] + 1}  -  {clock(f['train_s'])} in"
        if f.get("new_best"):
            text = "NEW BEST  " + text
        tip = self.c.create_text(x + 12, y - 12, text=text, anchor="sw", fill=INK, font=(FONT, 10), tags="tip")
        x0, y0, x1, y1 = self.c.bbox(tip)
        self.c.tag_lower(self.c.create_rectangle(x0 - 6, y0 - 4, x1 + 6, y1 + 4, fill=BG, outline=LINE, tags="tip"), tip)
