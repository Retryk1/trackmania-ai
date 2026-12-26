"""Every setting in one place. A copy is saved with each training run, so changes can't sneak in."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE = ROOT / "runs" / "a03" / "line.npy"           # track centre line from Part 1 (positions only, no key presses)

CFG = dict(
    decide_ms=50,                  # picks keys 20 times a second
    horizon=140,                   # looks 7 seconds ahead (140 decisions)
    per_m=0.01, per_ms=0.0012,     # reward: +metres gained, -time used
    layers=(1024, 1024, 1024), quantiles=16, n_step=3,
    buffer=4_000_000, warmup=20_000, batch=1024, uses=64,      # how often each moment gets studied
    lr=((0, 5e-4), (3e6, 2e-4), (10e6, 5e-5), (30e6, 1e-5)),
    eps=((0, 1.0), (30e3, 1.0), (300e3, 0.10), (3e6, 0.03), (10e6, 0.01)),   # share of random key choices
    kappa=0.005, tau=0.005, clip=10.0,
    saved_starts=0.5, bin_m=25, per_bin=48, focus=(425, 800), focus_weight=5.0, shake=0.7,
    zone=(400, 740),
    swerve_from=(430, 560), split_starts=0.5, split_keep=10,     # practice starts
    clip_from=(600, 1300), clip_share=0.6,                       # once the clip is found: practice starts from that run
    speed=40, max_ms=25_000, stuck_ms=2_000, off_m=30.0,
    # speed: runs are identical only while the game keeps up. At 75, one brain drove 18.79 to 22.99; at 50 it
    # depends on how busy the PC is; at 40 every repeat was identical.
)


def at(schedule, n):
    """A value that changes smoothly between the listed points."""
    a = schedule[0]
    for b in schedule[1:]:
        if n < b[0]:
            return a[1] + (b[1] - a[1]) * (n - a[0]) / (b[0] - a[0])
        a = b
    return a[1]
