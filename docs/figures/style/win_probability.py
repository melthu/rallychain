"""Figure: 3D rally so far to the chance that each player wins the rally. python3 win_probability.py OUT"""
import math
import sys

import court as c
from kit import NOTE, TEXT, TITLE, Fig, width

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
f.embed(X, TOP + 122, "Player 1", "2D pose, position", "blue", y)
f.embed(X, TOP + 182, "Player 2", "2D pose, position", "red", y)
f.embed(X, TOP + 242, "Shuttle", "position, velocity", "yellow", y)
f.embed(X, TOP + 302, "Racket", "planned", None, y, planned=True)
f.down(X + 241, y - 12, y - 3)
f.tokens(X + 18, y, ("blue", "red", "yellow", None), 8, 27, 18, (30, 21))
f.time(X + 18, X + 120, y + 102)
f.note(X + 130, y + 107, "every 0.1 s", "start")
f.arrow(X + 260, X + 316, y + 40)
f.wave(X + 290, TOP + 520)
f.note(X + 269, TOP + 517, ("positional", "encoding"), "end")
f.transformer(X + 319, TOP + 10, 222, 2)
f.arrow(X + 306, X + 333, TOP + 520)
cx, y = X + 608, TOP + 150                                          # read-out: the tokens at time t through one MLP (RallyNet.read), once from each side
f.text(cx, y, "Seen by", bold=True)
f.arrow(X + 545, cx - 48, y + 72)
f.box(cx - 46, y + 125, 92, 34, kind="learned")
f.text(cx, y + 148, "MLP")
for n, (dx, order) in enumerate(((-27, ("blue", "red", "yellow")), (27, ("red", "blue", "yellow")))):
    f.note(cx + dx, y + 24, ("Chou", "Momota")[n])
    f.tokens(cx + dx - 15, y + 37, order, 1, 30, 18, (30, 21))
    f.down(cx + dx, y + 101, y + 122)
    f.down(cx + dx, y + 162, y + 181)
    f.tokens(cx + dx - 21, y + 188, ("gray",) * 4, 3, 12, 12, (15, 15))
f.note(cx, y + 268, ("128 numbers", "each"))

# --- three classifiers: a picture of each, its answer, and the average where the lines join
X2, W2 = X + W + 30, 232
f.panel(X2, TOP, W2, HIGH, "green", "Classifiers", "Chou's chance, averaged")
LEFT, JOIN = X2 + 18, X2 + W2 - 18
for i, (name, note, p) in enumerate((("Logistic regression", "Chou wins or loses", WIN["logistic"]), ("4-class logistic", "and when the rally ends", WIN["logistic4"]), ("Boosted trees", "same 4 classes", WIN["trees4"]))):
    m = MID + (i - 1) * 156
    f.bend([(X + W + 2, MID), (X + W + 14, MID), (X + W + 14, m), (X2 - 3, m)]) if i != 1 else f.arrow(X + W + 2, X2 - 3, m)
    f.text(LEFT, m - 53, name, anchor="start", bold=True)
    f.rect(LEFT, m - 42, 112, 84, "plain", "boxedge", 1.5, 6)
    if i == 0:
        f.line([(LEFT + 10, m), (LEFT + 102, m)], "edge", 1.2)
        f.line([(LEFT + 10 + 92 * u, m + 27 - 54 / (1 + math.exp(-11 * (u - .5)))) for u in [k / 40 for k in range(41)]], width=2.4)
    if i == 1:                                                     # the four outcomes, for the player who hits next
        for k, word in enumerate((f"shot {NEXT + 1}", "later")):
            f.note(LEFT + 31 + k * 51, m - 23, word)
            for row, (outcome, color) in enumerate((("wins", "blue"), ("loses", "red"))):
                f.rect(LEFT + 6 + k * 51, m - 15 + row * 26, 49, 24, color, radius=3)
                f.text(LEFT + 30.5 + k * 51, m + 2.5 + row * 26, outcome, NOTE, color="white")
    if i == 2:
        f.tree(LEFT + 56, m - 24, 19, 2)
    f.arrow(LEFT + 115, LEFT + 131, m)
    f.text(LEFT + 153, m + 6, percent(p[NEXT]), bold=True)
    f.note(LEFT, m + 61, note, "start")
    if i != 1:
        f.bend([(LEFT + 174, m), (JOIN, m), (JOIN, MID), (JOIN + 18, MID)], head=False)
f.line([(LEFT + 174, MID), (JOIN + 18, MID)], width=1.7)

# --- output
OUT, X3 = MID - 250, X2 + W2 + 30
W3 = 1472 - X3
f.arrow(X2 + W2 - 1, X3 - 3, MID)
f.panel(X3, OUT, W3, 500, "card")
f.text(X3 + W3 / 2, OUT + 33, "Win probability", TITLE, bold=True)
f.text(X3 + W3 / 2, OUT + 56, "at time t", color="gray")
x, y, w, h = X3 + 54, OUT + 82, W3 - 70, 220                         # the chance before every shot
at = lambda v: y + h - (v - .35) / .3 * h
place = [x + 9 + i * (w - 18) / NEXT for i in range(NEXT + 1)]
for v in (.4, .5, .6):
    f.line([(x, at(v)), (x + w, at(v))], "edge", 1.2)
    f.note(x - 7, at(v) + 5, percent(v), "end")
for color, chances in (("red", [1 - p for p in P]), ("blue", P)):
    f.line([(a, at(p)) for a, p in zip(place, chances)], color, 2.8)
    for i, p in enumerate(chances):
        f.dot(place[i], at(p), 7 if i == NEXT else 4, color, "card", 1.2)
for i, a in enumerate(place):
    c.hit(f, a, y + h + 6, i, 7.5)
f.note(X3 + W3 / 2, y + h + 35, "just before each hit")
for n, (name, p, color) in enumerate((("Chou", P[NEXT], "blue"), ("Momota", 1 - P[NEXT], "red"))):
    y = OUT + 394 + n * 48
    f.dot(X3 + 21, y - 6, 7, color)
    f.text(X3 + 36, y, name, anchor="start")
    if name == WIN["won"]:
        f.note(X3 + 36 + width(name, TEXT) + 8, y, "won", "start")
    f.text(X3 + W3 - 12, y, percent(p), anchor="end", bold=True)
    f.rect(X3 + 36, y + 9, W3 - 48, 6, "data", radius=3)
    f.rect(X3 + 36, y + 9, (W3 - 48) * p, 6, "gray", radius=3)
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
