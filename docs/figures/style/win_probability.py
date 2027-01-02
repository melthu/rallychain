"""Figure: the last tokens of next shot's rally transformer to the chance that each player wins the rally. python3 win_probability.py OUT"""
import math
import sys

import court as c
from kit import NOTE, TEXT, TITLE, Fig, width

NEXT, WIN = 8, c.RALLY["win"]                                     # before shot 9, by Chou, counted from 0
P = [p if i % 2 == 0 else 1 - p for i, p in enumerate(WIN["hitter_wins"])]      # Chou's chance before every shot; he hits the odd ones
percent = lambda p: f"{p * 100:.0f}%"
TOP, HIGH = 8, 580
MID = TOP + HIGH / 2
OUT = MID - 250
f = Fig("win_probability", f"The rally transformer of the next shot model reads the rally so far twice, once from each player's side. It is not retrained. Its tokens at time t go through its MLP, which gives 128 numbers per side. Three classifiers turn them into the chance that Chou wins the rally, and their average comes out: {percent(P[NEXT])} before shot 9.", TOP + HIGH + 8)
SIDES = ((MID - 70, "Chou", ("blue", "red", "yellow")), (MID + 70, "Momota", ("red", "blue", "yellow")))

# --- input: the transformer of next_shot.py, run from each player's side
IN = 274
f.panel(8, OUT, IN, 500, "input")
f.text(8 + IN / 2, OUT + 33, "Rally transformer", TITLE, bold=True)
f.text(8 + IN / 2, OUT + 56, "from next shot, not retrained", color="gray")
for m, name, colors in SIDES:
    f.text(26, m - 42, f"From {name}'s side", anchor="start", bold=True)
    f.tokens(26, m - 30, colors, 8, 27, 18, (30, 21), lambda row, col: col == 7)
    f.rect(26 + 7 * 30 - 4, m - 34, 35, 68, "none", "ink", 2, 2)
    f.arrow(8 + IN + 2, 8 + IN + 41, m)
f.time(26, 128, MID + 128)
f.note(138, MID + 133, "every 0.1 s", "start")
f.key(26, MID + 168, c.WHO[:3], 28)

# --- the read-out: the three tokens of time t through one MLP (RallyNet.read)
X, W = 8 + IN + 44, 330
f.panel(X, TOP, W, HIGH, "bluepanel", "Last tokens", "at time t, same MLP as next shot")
f.box(X + 104, MID - 110, 60, 220, kind="learned")
f.text(X + 134, MID + 6, "MLP")
for m, name, colors in SIDES:
    f.tokens(X + 28, m - 30, colors, 1, 36, 18, (30, 21))
    f.arrow(X + 72, X + 101, m)
    f.arrow(X + 167, X + 192, m)
    f.numbers(X + 198, m - 32, c.RALLY["state"][name + " at shot 9"])
    f.note(X + 250, m + 52, "128 numbers")

# --- three classifiers: a picture of each, its answer, and the average where the lines join
X2, W2 = X + W + 44, 352
f.panel(X2, TOP, W2, HIGH, "green", "Classifiers", "Chou's chance, averaged")
LEFT, JOIN, BUS = X2 + 18, X2 + W2 - 22, X + W + 20
for m, name, colors in SIDES:
    f.line([(X + W + 2, m), (BUS, m)], width=1.7)
for i, (name, note, p) in enumerate((("Logistic regression", "who wins the rally", WIN["logistic"]), ("4-class logistic", "and when it ends", WIN["logistic4"]), ("Boosted trees", "same 4 classes", WIN["trees4"]))):
    m = MID + (i - 1) * 147
    if i != 1:
        f.bend([(BUS, MID), (BUS, m), (X2 - 3, m)])
    else:
        f.arrow(BUS, X2 - 3, m)
    f.text(LEFT, m - 51, name, anchor="start", bold=True)
    f.rect(LEFT, m - 41, 224, 82, "plain", "boxedge", 1.5, 6)
    if i == 0:
        f.line([(LEFT + 14, m), (LEFT + 210, m)], "edge", 1.2)
        f.line([(LEFT + 14 + 196 * u, m + 28 - 56 / (1 + math.exp(-11 * (u - .5)))) for u in [k / 40 for k in range(41)]], width=2.4)
    if i == 1:
        for k, word in enumerate((f"on shot {NEXT + 1}", "later")):
            f.note(LEFT + 59 + k * 106, m - 22, word)
            for row, (outcome, color) in enumerate((("Chou wins", "blue"), ("Momota wins", "red"))):
                f.rect(LEFT + 7 + k * 106, m - 14 + row * 26, 104, 24, color, radius=3)
                f.text(LEFT + 59 + k * 106, m + 3.5 + row * 26, outcome, NOTE, color="white")
    if i == 2:
        for dx, leaf in ((-60, 2), (8, 0)):
            f.tree(LEFT + 112 + dx, m - 17, 14, leaf)
        for dx, mark in ((-26, "+"), (42, "+"), (67, "…")):
            f.text(LEFT + 112 + dx, m + 6, mark, TITLE, bold=True)
    f.arrow(LEFT + 227, LEFT + 248, m)
    f.text(LEFT + 270, m + 6, percent(p[NEXT]), bold=True)
    f.note(LEFT, m + 60, note, "start")
    if i != 1:
        f.bend([(LEFT + 290, m), (JOIN, m), (JOIN, MID), (JOIN + 22, MID)], head=False)
f.line([(LEFT + 290, MID), (JOIN + 22, MID)], width=1.7)

# --- output
X3 = X2 + W2 + 30
W3 = 1472 - X3
f.arrow(X2 + W2 - 1, X3 - 3, MID)
f.panel(X3, OUT, W3, 500, "card")
f.text(X3 + W3 / 2, OUT + 33, "Win probability", TITLE, bold=True)
f.text(X3 + W3 / 2, OUT + 56, "at time t", color="gray")
x, y, w, h = X3 + 60, OUT + 78, W3 - 82, 236                         # the chance before every shot
at = lambda v: y + h - (v - .35) / .3 * h
place = [x + 14 + i * (w - 28) / NEXT for i in range(NEXT + 1)]
for v in (.4, .5, .6):
    f.line([(x, at(v)), (x + w, at(v))], "edge", 1.2)
    f.note(x - 7, at(v) + 5, percent(v), "end")
for color, chances in (("red", [1 - p for p in P]), ("blue", P)):
    f.line([(a, at(p)) for a, p in zip(place, chances)], color, 2.8)
    for i, p in enumerate(chances):
        f.dot(place[i], at(p), 7 if i == NEXT else 4, color, "card", 1.2)
for i, a in enumerate(place):
    c.hit(f, a, y + h + 4, i, 8.5)
f.note(x + w / 2, y + h + 34, "just before each hit")
y, left, full = OUT + 418, X3 + 18, W3 - 36                          # the two chances add up to 100%, so they share one bar
f.dot(left + 7, y - 6, 7, "blue")
f.text(left + 21, y, "Chou", anchor="start")
f.note(left + 21 + width("Chou", TEXT) + 8, y, "won the rally", "start")
f.dot(left + full - 7, y - 6, 7, "red")
f.text(left + full - 21, y, "Momota", anchor="end")
f.rect(left, y + 14, full * P[NEXT] - 1, 34, "blue", radius=5)
f.rect(left + full * P[NEXT] + 1, y + 14, full * (1 - P[NEXT]) - 1, 34, "red", radius=5)
f.text(left + full * P[NEXT] / 2, y + 37.5, percent(P[NEXT]), bold=True, color="white")
f.text(left + full * (1 + P[NEXT]) / 2, y + 37.5, percent(1 - P[NEXT]), bold=True, color="white")
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
