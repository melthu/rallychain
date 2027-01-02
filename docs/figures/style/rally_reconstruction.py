"""Figure: broadcast video to 3D rally. python3 rally_reconstruction.py OUT"""
import sys

import numpy as np

import court as c
from kit import GAP, TEXT, TITLE, Fig

TOP, BOTTOM = 8, 752
f = Fig("rally_reconstruction", "Broadcast video goes in. Each frame is read for the court, the players and the shuttle, with 3D bodies and rackets in testing. Boosted trees find the hits, each flight is fitted with gravity and drag, and a 3D rally comes out.", 760)
HIT = c.HITS[4]                                                   # shot 5, Chou's drop from the back court
TRACK = [fr["shuttle"][:2] for fr in c.FRAMES[c.HITS[5]:c.HITS[7]] if fr["shuttle"][2]]   # shots 6 and 7 as tracked


def fit(points, x, y, w, h, stretch=False):
    """Places the points in a box, in proportion unless stretch."""
    lo, hi = np.min(points, 0), np.max(points, 0)
    k = np.array((w, h)) / (hi - lo)
    k = k if stretch else np.full(2, k.min())
    return lambda p: (np.array(p) - (lo + hi) / 2) * k + (x + w / 2, y + h / 2)


# --- input
MID, HIGH = (TOP + BOTTOM) / 2, 536                               # input and output boxes: same height, same middle
OUT = MID - HIGH / 2
f.panel(8, OUT, 226, HIGH, "input")
f.text(121, OUT + 33, "Broadcast video", TITLE, bold=True)
f.text(121, OUT + 56, "one rally", color="gray")
SHOWN, tall = [int(t) for t in np.linspace(c.HITS[3], HIT, 4)], 110    # one piece of film: four moments between two hits
f.rect(22, OUT + 74, 198, 4 * tall + 4, "black", radius=6)
for i, frame in enumerate(SHOWN):
    c.video(f, 40, OUT + 78 + i * tall, 162, tall - 4, frame, area=(170, 62, 940, 615))
for i in range(4 * 6):
    for x in (27, 208):
        f.rect(x, OUT + 81 + i * tall / 6, 7, 9, "white", radius=2, opacity=.85)

# --- 2D
X, W = 234 + GAP, 420
f.panel(X, TOP, W, BOTTOM - TOP, "green", "Read each frame")
PITCH = 171
for i, (name, title, sub, kind) in enumerate((("Court", "Camera fit", "to the court lines", "plain"), ("Players", "YOLO", "2D pose, 17 joints", "network"), ("Shuttle", "WASB", "3 frames at a time", "network"), ("3D pose, rackets", "SAM 3D Body", "RacketVision", "network"))):
    y, h, testing = TOP + 52 + i * PITCH, PITCH - 11, i == 3
    f.panel(X + 12, y, W - 24, h, "testing" if testing else "card")
    f.text(X + 28, y + 28, name, anchor="start", bold=True)
    m = y + h / 2
    f.bend([(236, MID), (249, MID), (249, m), (X + 9, m)])
    f.box(X + 28, m - 26 + (8 if not testing else 2), 158, 54, title, sub, kind)
    if testing:
        f.tag(X + 28, y + h - 31)
    f.arrow(X + 190, X + 214, m)
    f.arrow(X + W - 9, X + W + GAP - 3, m)
    x, w, ph = X + 219, 176, h - 24
    cx = x + w / 2
    f.picture(x, y + 12, w, ph, "floor" if i else "night")
    if i == 0:
        place = fit([c.camera((a, b, 0)) for a in (0, c.W) for b in (0, c.L)], x + 10, y + 22, w - 20, ph - 20)
        for a, b in c.LINES:
            f.line([place(c.camera((*a, 0))), place(c.camera((*b, 0)))], "white", 1.8)
    if i in (1, 3):
        for person, color, dx in zip(c.FRAMES[HIT]["players"], ("blue", "red"), (-40, 40)):
            middle, k = np.mean([j[0] for j in person["joints"] if j]), 46 if i == 1 else 37
            view = lambda p: (cx + dx + (p[0] - middle) * k, m + 58 - p[2] * k)
            c.player(f, person, view, color, 4.4)
            if testing:
                c.racket(f, person, view, color, 1.1)
    if i == 2:
        place = fit(TRACK, x + 14, y + 26, w - 28, ph - 28)
        for p in TRACK:
            c.tracked(f, *place(p), 3.6)
    f.end_picture()

# --- 3D
X = X + W + GAP
W = 396
f.panel(X, TOP, W, BOTTOM - TOP, "bluepanel", "Reconstruct in 3D")
y = TOP + 52
f.panel(X + 12, y, W - 24, 232, "card")
f.text(X + 28, y + 28, "Hit finder", anchor="start", bold=True)
f.box(X + 24, y + 56, 132, 100, kind="learned")
f.tree(X + 89, y + 72, 18, 2)
f.text(X + 90, y + 144, "Boosted trees", bold=True)
f.arrow(X + 159, X + 181, y + 106)
base, x0 = y + 156, X + 188
for q in c.FLIGHTS:
    x = x0 + 8 + (q["hit"] - c.HITS[0]) / (c.HITS[-1] - c.HITS[0]) * 160
    f.raw(f'<path d="M{x - 5:.1f} {base}C{x - 2:.1f} {base} {x - 2:.1f} {base - 100} {x:.1f} {base - 100}C{x + 2:.1f} {base - 100} {x + 2:.1f} {base} {x + 5:.1f} {base}Z" fill="@{c.COLOR[q["by"]]}"/>')
f.line([(x0, base), (x0 + 176, base)], width=1.3)
f.text(x0 + 88, base + 24, "Hit times")
f.note(X + 90, base + 23, "every frame")
f.key(X + 62, y + 210, c.WHO[:1])
f.key(X + 222, y + 210, c.WHO[1:2])
f.down(X + W / 2, y + 232, y + 262)

y = TOP + 314
f.panel(X + 12, y, W - 24, BOTTOM - 12 - y, "card")
f.text(X + 28, y + 28, "Physics fit", anchor="start", bold=True)
pw, ph = 168, 262
f.picture(X + 24, y + 46, pw, ph)
paths = [[c.camera(p) for p in c.FLIGHTS[i]["path"]] for i in (5, 6)]
place = fit(paths[0] + paths[1] + TRACK, X + 40, y + 66, pw - 32, ph - 40, stretch=True)
for path in paths:
    f.line([place(p) for p in path], "shuttle", 3)
for p in TRACK:
    c.tracked(f, *place(p), 3.2)
f.end_picture()
f.text(X + 24 + pw / 2, y + 334, "Shuttle", bold=True)
f.note(X + 24 + pw / 2, y + 354, ("gravity and drag,", "fitted to the track"))
x = X + W - 24 - pw
f.picture(x, y + 46, pw, ph, "floor")
person = c.FRAMES[HIT]["players"][0]
middle = np.mean([j[0] for j in person["joints"] if j])
view = lambda p: (x + 96 + (p[0] - middle) * 62, y + 290 - p[2] * 62)
c.player(f, person, view, "blue", 7)
c.racket(f, person, view, "blue", 1.5, planned=True)
a, b = (np.array(person["joints"][i], float) for i in c.ARM["blue"])
hx, hy = view(b + .9 * (b - a) / np.linalg.norm(b - a))
f.line([(hx + (x - 4 - hx) * u, hy - 62 * u - 60 * u * (1 - u) + 44 * u * u) for u in np.linspace(0, 1, 24)], "shuttle", 3)
f.line([(hx + (x - 4 - hx) * u, hy + 52 * u + 50 * u * u) for u in np.linspace(0, 1, 24)], "shuttle", 3)
c.shuttle(f, hx, hy, 7)
f.end_picture()
f.text(x + pw / 2, y + 334, "Contact", bold=True)
f.note(x + pw / 2, y + 354, ("flights meet", "near the hitter"))

# --- output
X = X + W + GAP
W = 1472 - X
f.arrow(X - GAP + 2, X - 3, (TOP + BOTTOM) / 2)
f.panel(X, OUT, W, HIGH, "card")
f.text(X + W / 2, OUT + 33, "3D rally", TITLE, bold=True)
c.scene(f, X + 10, OUT + 50, W - 20, 250, HIT, 9, whole=True, hits={1: (-3, -17), 3: (14, -5), 4: (-17, 0), 5: (-16, 2), 7: (13, 5), 8: (1, -13)})
f.text(X + 18, OUT + 332, "Hits", anchor="start", bold=True)
f.text(X + 60, OUT + 332, "who and when", anchor="start", color="gray")
c.timeline(f, X + 18, X + W - 18, OUT + 361, 9, c.HITS[8] + 6)
f.key(X + 18, OUT + 399, c.WHO[:3] + (("testing", "3D pose, testing"), ("testing", "Rackets, testing")), 28)
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
