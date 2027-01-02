"""Figure: 3D rally so far to the chance that each player wins the rally. python3 win_probability.py OUT"""
import math
import sys

import court as c
from kit import TITLE, Fig

NEXT, WIN = 8, c.RALLY["win"]                                     # before shot 9, by Chou, counted from 0
P = [p if i % 2 == 0 else 1 - p for i, p in enumerate(WIN["hitter_wins"])]      # Chou's chance before every shot; he hits the odd ones
percent = lambda p: f"{p * 100:.0f}%"
TOP, HIGH = 8, 610
MID = TOP + HIGH / 2
f = Fig("win_probability", f"The 3D rally so far goes into the rally transformer of the next shot model, which is not retrained. It reads the rally once from each player's side. Three classifiers turn the result into the chance that the hitter wins the rally, and their average comes out: {percent(P[NEXT])} for Chou before shot 9.", TOP + HIGH + 8)

# --- input
IN = 250
f.panel(8, MID - 250, IN, 500, "input")
f.text(8 + IN / 2, MID - 217, "3D rally", TITLE, bold=True)
f.text(8 + IN / 2, MID - 194, "up to time t", color="gray")
NOW = c.HITS[NEXT] - 2                                            # time t: just before Chou hits shot 9
c.scene(f, 18, MID - 180, IN - 20, 210, NOW, NEXT, hits={1: (-4, -16), 3: (13, -8), 7: (12, 6), 2: (-6, -6)})
f.text(26, MID + 62, "Hits", anchor="start", bold=True)
f.text(68, MID + 62, "who and when", anchor="start", color="gray")
x0, x1, y = 26, 8 + IN - 20, MID + 92
c.timeline(f, x0, x1, y, NEXT, NOW)
f.line([(x1, y - 11), (x1, y + 11)], width=2.4)
f.text(x1, y + 31, "t", bold=True)
f.key(26, MID + 142, c.WHO)

# --- the rally transformer, as in next_shot.py
X, W = 8 + IN + 32, 672
f.arrow(8 + IN + 2, X - 3, MID)
f.panel(X, TOP, W, HIGH, "bluepanel", "Rally transformer", "from next shot, not retrained")
y = TOP + 370
f.embed(X, TOP + 122, "Hitter", "2D pose, position", "blue", y)
f.embed(X, TOP + 182, "Opponent", "2D pose, position", "red", y)
f.embed(X, TOP + 242, "Shuttle", "position, velocity", "yellow", y)
f.embed(X, TOP + 302, "Racket", "planned", None, y, planned=True)
f.down(X + 241, y - 12, y - 3)
f.tokens(X + 18, y, ("blue", "red", "yellow", None), 8, 27, 18, (30, 21))
f.time(X + 18, X + 120, y + 102)
f.arrow(X + 260, X + 316, y + 40)
f.wave(X + 290, TOP + 520)
f.note(X + 269, TOP + 517, ("positional", "encoding"), "end")
f.transformer(X + 319, TOP + 10, 222, 2)
f.arrow(X + 306, X + 333, TOP + 520)
cx = X + 616
f.note(cx, MID + 1, ("one run from", "each side"))
for y, name, color in ((MID - 176, "Hitter", "blue"), (MID + 72, "Opponent", "red")):
    f.arrow(X + 545, X + 571, y + 52)
    f.text(cx, y, name, bold=True)
    f.tokens(cx - 22, y + 14, (color,) * 5, 3, 13, 13, (16, 16))
    f.note(cx, y + 114, "128 numbers")

# --- three classifiers: a picture of each, its answer, and the average where the lines join
X2, W2 = X + W + 30, 226
f.panel(X2, TOP, W2, HIGH, "green", "Classifiers", "averaged")
LEFT, JOIN = X2 + 18, X2 + W2 - 14
for i, (name, note, p) in enumerate((("Logistic regression", "hitter minus opponent", WIN["logistic"]), ("4-class logistic", "ends now or later", WIN["logistic4"]), ("Boosted trees", "same 4 classes", WIN["trees4"]))):
    m = MID + (i - 1) * 156
    f.bend([(X + W + 2, MID), (X + W + 14, MID), (X + W + 14, m), (X2 - 3, m)]) if i != 1 else f.arrow(X + W + 2, X2 - 3, m)
    f.text(LEFT, m - 50, name, anchor="start", bold=True)
    f.rect(LEFT, m - 38, 104, 76, "plain", "boxedge", 1.5, 6)
    if i == 0:
        f.line([(LEFT + 10, m), (LEFT + 94, m)], "edge", 1.2)
        f.line([(LEFT + 10 + 84 * u, m + 27 - 54 / (1 + math.exp(-11 * (u - .5)))) for u in [k / 40 for k in range(41)]], width=2.4)
    if i == 1:
        for r, (word, color) in enumerate((("win", "blue"), ("lose", "red"))):
            f.note(LEFT + 40, m - 9 + r * 30, word, "end")
            for k in range(2):
                f.rect(LEFT + 46 + k * 26, m - 27 + r * 30, 23, 24, color, radius=3)
    if i == 2:
        f.tree(LEFT + 52, m - 23, 18, 2)
    f.arrow(LEFT + 108, LEFT + 126, m)
    f.text(LEFT + 148, m + 6, percent(p[NEXT]), bold=True)
    f.note(LEFT, m + 58, note, "start")
    if i != 1:
        f.bend([(LEFT + 170, m), (JOIN, m), (JOIN, MID), (JOIN + 14, MID)], head=False)
f.line([(LEFT + 170, MID), (JOIN + 14, MID)], width=1.7)

# --- output
OUT, X3 = MID - 250, X2 + W2 + 30
W3 = 1472 - X3
f.arrow(X2 + W2 - 1, X3 - 3, MID)
f.panel(X3, OUT, W3, 500, "card")
f.text(X3 + W3 / 2, OUT + 33, "Win probability", TITLE, bold=True)
f.text(X3 + W3 / 2, OUT + 56, "before shot 9", color="gray")
x, w = X3 + 18, W3 - 36
cut = P[NEXT] * w
f.rect(x, OUT + 84, cut - 2, 54, "blue", radius=6)
f.rect(x + cut + 2, OUT + 84, w - cut - 2, 54, "red", radius=6)
f.text(x + cut / 2, OUT + 119, percent(P[NEXT]), TITLE, bold=True, color="white")
f.text(x + (cut + w) / 2, OUT + 119, percent(1 - P[NEXT]), TITLE, bold=True, color="white")
f.text(x, OUT + 163, "Chou", anchor="start", bold=True)
f.text(x + w, OUT + 163, "Momota", anchor="end", bold=True)
f.note(x, OUT + 182, "won the rally", "start")
f.text(x, OUT + 234, "Chou", anchor="start", bold=True)
f.text(x + 52, OUT + 234, "before each shot", anchor="start", color="gray")
left, low, high = x + 40, OUT + 440, OUT + 258
at = lambda v: low - (v - .4) / .25 * (low - high)
place = [left + 14 + i * (w - 40 - 26) / NEXT for i in range(NEXT + 1)]
for v in (.4, .5, .6):
    f.line([(left, at(v)), (x + w, at(v))], "edge", 1.2)
    f.note(left - 6, at(v) + 5, percent(v), "end")
f.line([(a, at(p)) for a, p in zip(place, P)], "blue", 2.6)
for i, (a, p) in enumerate(zip(place, P)):
    f.dot(a, at(p), 6.5 if i == NEXT else 4, "blue", "card", 1.2)
    c.hit(f, a, low + 22, i, 7.5)
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
