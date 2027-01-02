"""Figure: 3D rally so far to a chance for every next shot. python3 next_shot.py OUT"""
import sys

import numpy as np

import court as c
from kit import GAP, TEXT, TITLE, Fig, width

P, NAMES, PLAYED = (c.RALLY["next_shot"][k] for k in ("p", "names", "played"))
BEST = sorted(range(len(P)), key=lambda i: -P[i])[:4]
NEXT = 7                                                          # the flight to predict, counted from 0: shot 8, by Momota
END = {"straight drop": (4.7, 8.7, 0, 2.4), "cross drop": (1.0, 8.3, 0, 2.0), "cross clear": (1.1, 12.7, 0, 12)}       # sketched: landing, then rise
percent = lambda p: f"{p * 100:.0f}%"
TOP = 8
f = Fig("next_shot", "The 3D rally so far goes into three models: boosted trees, a flight transformer and a rally transformer with track attention, frame attention and feed-forward layers. Their chances are mixed, adjusted by what each player has played more or less than expected in earlier rallies of the match, and a chance for every next shot comes out: " + ", ".join(f"{NAMES[i]} {percent(P[i])}" for i in BEST) + ".", 1292)

# --- input
IN, MID = 270, 620
f.panel(8, MID - 250, IN, 500, "input")
f.text(8 + IN / 2, MID - 217, "3D rally", TITLE, bold=True)
f.text(8 + IN / 2, MID - 194, "up to time t", color="gray")
NOW = c.HITS[NEXT] - 2                                            # time t: just before Momota hits shot 8
c.scene(f, 18, MID - 180, IN - 20, 210, NOW, NEXT, hits={1: (-5, -17), 3: (14, -12)})
f.text(26, MID + 62, "Hits", anchor="start", bold=True)
f.text(68, MID + 62, "who and when", anchor="start", color="gray")
x0, x1, y = 26, 8 + IN - 26, MID + 92
c.timeline(f, x0, x1, y, NEXT, NOW)
f.line([(x1, y - 11), (x1, y + 11)], width=2.4)
f.text(x1, y + 31, "t", bold=True)
f.key(26, MID + 142, c.WHO)

# --- three models
X, W = 8 + IN + 44, 714
ROWS = ((TOP, 198, TOP + 118), (TOP + 210, 444, TOP + 210 + 222), (TOP + 666, 610, TOP + 666 + 305))
for (y, h, m), tint, name, note in zip(ROWS, ("green", "cream", "bluepanel"), ("Boosted trees", "Flight transformer", "Rally transformer"),
                                       ("one row per shot (237 numbers)", "one shot at a time", "one moment at a time")):
    f.panel(X, y, W, h, tint, name, note)
    f.bend([(8 + IN + 2, MID), (8 + IN + 20, MID), (8 + IN + 20, m), (X - 3, m)])
    f.bend([(X + W + 2, m), (X + W + 20, m), (X + W + 20, MID), (X + W + 41, MID)])

m = ROWS[0][2]
x, cell = X + 18, 76                                              # the row's 237 numbers in four groups; recount after a retrain
for i, (name, count) in enumerate((("2D pose", 130), ("position", 63), ("flights", 36), ("context", 8))):
    f.note(x + cell * (i + .5), m - 25, name)
    f.rect(x + cell * i, m - 17, cell, 50, "plain", "boxedge", 1.5, 0)
    f.text(x + cell * (i + .5), m + 56, str(count), bold=True)
for person, color, at in zip(c.FRAMES[NOW]["players"], ("blue", "red"), (.28, .72)):
    middle = np.mean([j[0] for j in person["joints"] if j])
    c.player(f, person, lambda p: (x + cell * at + (p[0] - middle) * 23, m + 29 - p[2] * 23), color, 2.3)
f.rect(x + cell + 9, m - 7, 58, 30, "floor", radius=1)             # the court from above, feet now and a moment ago
f.line([(x + cell * 1.5, m - 7), (x + cell * 1.5, m + 23)], "white", 1.3)
def spot(k, p):
    feet = np.mean(sorted((j for j in c.FRAMES[k]["players"][p]["joints"] if j), key=lambda j: j[2])[:2], 0)
    return x + cell + 9 + feet[1] / 13.4 * 58, m - 7 + feet[0] / 6.1 * 30


for p, color in ((0, "blue"), (1, "red")):
    f.line([spot(NOW - 11, p), spot(NOW, p)], "white", 2)
    f.dot(*spot(NOW, p), 4.5, color, "white", 1)
for k in (NEXT - 2, NEXT - 1):                                     # the last two flights from the side
    f.line([(x + cell * 2 + 8 + p[1] / 13.4 * 60, m + 27 - p[2] * 9) for p in c.FLIGHTS[k]["path"]], "yellow", 2.2)
f.line([(x + cell * 2.5, m + 27), (x + cell * 2.5, m + 13)], "gray", 1.5)
f.line([(x + cell * 2 + 8, m + 27), (x + cell * 3 - 8, m + 27)], "gray", 1.2)
times = np.array(c.HITS[NEXT - 4:NEXT + 1], float)                 # the last hits in time
f.line([(x + cell * 3 + 10, m + 8), (x + cell * 4 - 10, m + 8)], width=1.3)
for i, t in enumerate((times - times[0]) / (times[-1] - times[0])):
    f.dot(x + cell * 3 + 12 + t * (cell - 24), m + 8, 4.5, ("red", "blue")[i % 2])
start = x + cell * 4 + 3
for y, name, sub, leaves in ((m - 38, "Shot", "18 types", (2, 0, 1)), (m + 46, "Direction", "given the shot", (1, 3, 0))):
    f.bend([(start, m + 8), (start + 14, m + 8), (start + 14, y), (start + 34, y)])
    for i, leaf in enumerate(leaves):
        f.tree(start + 59 + i * 60, y - 16, 14, leaf)
        f.text((start + 89 if i < 2 else start + 92) + i * 60, y + 7, "+" if i < 2 else "…", TITLE, bold=True, anchor="middle" if i < 2 else "start")
    f.arrow(start + 240, start + 264, y)
    f.text(start + 320, y - 2, name, bold=True)
    f.note(start + 320, y + 16, sub)

PLAYER = "2D pose, position"                                          # what every player token holds


y0, _, m = ROWS[1]
y = y0 + 266                                                       # the sequence, left to right
for at, name in ((110, "Hitter"), (154, "Opponent")):
    f.text(X + 140, y0 + at, name, anchor="end", bold=True)
    f.note(X + 140, y0 + at + 18, PLAYER, "end")
f.box(X + 145, y0 + 94, 44, 78, kind="learned")                    # one MLP and one token for both players
f.text(X + 167, y0 + 139, "MLP")
f.arrow(X + 190, X + 204, y0 + 133)
f.pair(X + 206, y0 + 101, 24, 32)
f.bend([(X + 232, y0 + 133), (X + 241, y0 + 133), (X + 241, y - 8)], head=False, r=6)
f.embed(X, y0 + 206, "Shuttle", "whole flight", "yellow", y)
f.down(X + 241, y - 12, y - 3)
f.turns(X + 18, y, 6, 17, 42, 42.4)
f.text(X + 257, y + 27, "?", bold=True)
f.time(X + 18, X + 120, y + 63)
f.arrow(X + 268, X + 279, y + 21)
f.plus(X + 290, y + 21, 10)
f.arrow(X + 302, X + 316, y + 21)
f.wave(X + 290, y + 86)
f.up(X + 290, y + 71, y + 33)
f.note(X + 269, y + 83, ("positional", "encoding"), "end")
f.transformer(X + 319, y0 + 22, 222, 2, ("red", "blue"), ("Self", "feed"))
cx = X + 634
f.arrow(X + 545, X + 571, y0 + 74)
f.head(cx, y0 + 26, "Flight head", "6 numbers")
f.down(cx, y0 + 139, y0 + 157)
x, y = X + 582, y0 + 228
f.line([(x - 4, y), (x + 106, y)], width=1.3)
f.line([(x + 54, y), (x + 54, y - 16)], width=1.3)
for reach, rise in ((100, 66), (92, 50), (96, 28), (69, 25), (82, 15)):
    f.line([(x + reach * u, y - 22 * (1 - u) - 3 * rise * u * (1 - u)) for u in np.linspace(0, 1, 24)], "yellow", 2)
f.dot(x, y - 22, 5, "yellow")
f.note(cx, y + 21, ("100 possible", "next flights"))
f.down(cx, y + 50, y + 68)
f.box(cx - 66, y + 71, 132, 50, "MLP", "names each", "learned")
for side, name, lines in ((-66, "Shot", "18 types"), (25, "Direction", "given the shot")):
    f.bend([(cx, y + 123), (cx, y + 134), (cx + side, y + 134), (cx + side, y + 145)], head=False, r=6)
    f.down(cx + side, y + 143, y + 155)
    f.text(cx + side, y + 173, name, bold=True)
    f.note(cx + side, y + 191, lines)

y0, _, m = ROWS[2]
y = y0 + 370                                                       # the grid: one column per moment
f.embed(X, y0 + 122, "Hitter", PLAYER, "red", y)
f.embed(X, y0 + 182, "Opponent", PLAYER, "blue", y)
f.embed(X, y0 + 242, "Shuttle", "position, velocity", "yellow", y)
f.embed(X, y0 + 302, "Racket", "planned", None, y, planned=True)
f.down(X + 241, y - 12, y - 3)
f.tokens(X + 18, y, ("red", "blue", "yellow", None), 8, 27, 18, (30, 21))
f.time(X + 18, X + 120, y + 102)
f.note(X + 130, y + 107, "every 0.1 s", "start")
f.arrow(X + 260, X + 316, y + 40)
f.wave(X + 290, y0 + 520)
f.note(X + 269, y0 + 517, ("positional", "encoding"), "end")
f.transformer(X + 319, y0 + 10, 222, 2, ("red", "blue"))
f.arrow(X + 306, X + 333, y0 + 520)
cx = X + 634                                                       # the read-out: RallyNet.read, then a head each
f.text(cx, y0 + 62, "Last tokens", bold=True)
f.note(cx, y0 + 80, "at time t")
f.arrow(X + 545, cx - 19, y0 + 122)
f.tokens(cx - 13.5, y0 + 92, ("red", "blue", "yellow"), 1, 27, 18, (30, 21))
f.down(cx, y0 + 156, y0 + 173)
f.box(cx - 30, y0 + 176, 60, 34, kind="learned")
f.text(cx, y0 + 199, "MLP")
f.down(cx, y0 + 212, y0 + 229)
f.numbers(cx - 52, y0 + 232, c.RALLY["state"]["Momota at shot 8"])
f.note(cx, y0 + 315, "128 numbers")
for y, name, sub in ((y0 + 346, "Shot head", "18 types"), (y0 + 482, "Direction head", "given the shot")):
    f.head(cx + 9, y, name, sub)
    f.bend([(cx - 55, y0 + 262), (X + 569, y0 + 262), (X + 569, y + 48), (cx - 31, y + 48)], r=6)

# --- combine
X2 = X + W + 44
f.box(X2, MID - 60, 106, 120, "Mix", ("weighted", "product"), "learned")
f.down(X2 + 53, MID + 62, MID + 94)
f.box(X2, MID + 97, 106, 130, ("Player", "habits"), ("earlier", "rallies"), "learned")

# --- output
OUT = MID - 250
X3 = X2 + 106 + GAP
W3 = 1472 - X3
f.arrow(X2 + 108, X3 - 3, MID + 162)
f.panel(X3, OUT, W3, 500, "card")
f.text(X3 + W3 / 2, OUT + 33, "Next shot", TITLE, bold=True)
f.text(X3 + W3 / 2, OUT + 56, f"shot {NEXT + 1}", color="gray")


def route(i):
    """The real flight of the shot that was played, a sketched one for the others."""
    if i == PLAYED:
        return c.FLIGHTS[NEXT]["path"]
    start, (*end, rise) = np.array(c.FLIGHTS[NEXT]["path"][0]), END[NAMES[i]]
    return [start + (np.array(end) - start) * u + np.array([0, 0, rise * u * (1 - u)]) for u in np.linspace(0, 1, 30)]


def letter(x, y, n):
    """A to D: joins a flight on the court to its row below."""
    f.dot(x, y, 8.5, "white", "black", 1.3)
    f.text(x, y + 4.6, "ABCD"[n], 13, bold=True, color="black")


def options(view):
    """The four likeliest shots, thicker = likelier. Dashed = sketched, solid = the one that was played."""
    ends = []
    for n, i in reversed(list(enumerate(BEST))):
        path = [view(p) for p in route(i)]
        f.line(path, "shuttle", 1.4 + P[i] * 7, "" if i == PLAYED else "7 6")
        ends.append((path[-1][0] + (11 if n == 2 else 0), path[-1][1] + (3 if n == 2 else 0), n))      # C moved off the player
    for end in ends:
        letter(*end)


c.scene(f, X3 + 10, OUT + 70, W3 - 20, 210, c.HITS[NEXT], NEXT, extra=options, room=[p for i in BEST for p in route(i)], paths=False)
for n, i in enumerate(BEST):
    y = OUT + 310 + n * 41
    letter(X3 + 21, y - 6, n)
    f.text(X3 + 36, y, NAMES[i].capitalize(), anchor="start")
    if i == PLAYED:
        f.note(X3 + 36 + width(NAMES[i], TEXT) + 6, y, "played", "start")
    f.text(X3 + W3 - 12, y, percent(P[i]), anchor="end", bold=True)
    f.rect(X3 + 36, y + 9, W3 - 48, 6, "data", radius=3)
    f.rect(X3 + 36, y + 9, (W3 - 48) * P[i], 6, "gray", radius=3)
f.text(X3 + 36, OUT + 478, f"{len(P) - 4} others", anchor="start", color="gray")
f.text(X3 + W3 - 12, OUT + 478, percent(1 - sum(P[i] for i in BEST)), anchor="end", color="gray")
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
