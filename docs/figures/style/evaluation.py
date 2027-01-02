"""Figure: how the 94 matches are split and scored. Counts come from splits/. python3 evaluation.py OUT"""
import csv
import os
import sys
from collections import Counter

from kit import GAP, TITLE, WIDTH, Fig

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "splits")
read = lambda name: list(csv.DictReader(open(os.path.join(SPLITS, name + ".csv"))))
TEST, CANARY = ({m["match"] for m in read(k + "_matches")} for k in ("test", "canary"))
MATCHES = sorted(read("matches"), key=lambda m: m["date"])
ROLE = ["test" if m["match"] in TEST else "canary" if m["match"] in CANARY else "folds" for m in MATCHES]
COUNT = Counter(ROLE)
FOLDS = [n for _, n in sorted(Counter(m["fold_a"] for m in read("folds")).items())]
assert sum(FOLDS) == COUNT["folds"] and ROLE[-COUNT["test"]:] == ["test"] * COUNT["test"]      # the test matches are the newest
RECONSTRUCTED, PREDICTED = 69, 67             # matches in the stroke file, and without the two flagged damaged_clip (scripts/eval/retrain_call.sh, PR 29)

TOP, HIGH, END = 8, 470, 422                 # the middle panel, and the input and output cards
MID, OUT = TOP + HIGH / 2, TOP + (HIGH - END) / 2
f = Fig("evaluation", f"{len(MATCHES)} matches are split whole. The {COUNT['test']} newest are the test set, {COUNT['canary']} are canary matches, and {COUNT['folds']} are in five folds. In each of five rounds the models train on four folds and are scored on the fifth, so every match is scored once. Rally reconstruction is scored on {RECONSTRUCTED} of them, next shot and win probability on {PREDICTED}.", HIGH + 16)
FILL = {"folds": "floorfade", "train": "floorfade", "score": "floor", "test": "gray", "left out": "data"}


def match(x, y, role, size=22):
    """One cell is one match, in every panel."""
    if role == "canary":
        f.rect(x + .8, y + .8, size - 1.6, size - 1.6, "plain", "inputedge", 1.6, 3)
    else:
        f.rect(x, y, size, size, FILL[role], radius=3 if size > 15 else 2)


def title(x, w, name, note):
    f.text(x + w / 2, OUT + 33, name, TITLE, bold=True)
    f.text(x + w / 2, OUT + 56, note, color="gray")


# --- input: all matches, oldest first
W = 372
f.panel(8, OUT, W, END, "input")
title(8, W, f"{len(MATCHES)} matches", "oldest to newest")
for i, role in enumerate(ROLE):
    match(29 + i % 12 * 28, OUT + 78 + i // 12 * 28, role)
for i, (role, name, note) in enumerate((("folds", f"{COUNT['folds']} in five folds", "training and scores"), ("canary", f"{COUNT['canary']} canary", "to check overfitting"), ("test", f"{COUNT['test']} test", "locked for the final test"))):
    y = OUT + 334 + i * 32
    match(29, y - 16, role)
    f.text(61, y, name, anchor="start")
    f.note(200, y, note, "start")

# --- five rounds
X, W2, LEFT, PITCH = 8 + W + GAP + 12, 660, 110, 110
f.panel(X, TOP, W2, HIGH, "green", "Cross-validation", "train on four folds, score the fifth")
for k, n in enumerate(FOLDS):
    x = X + LEFT + k * PITCH
    f.text(x + 47, TOP + 104, f"Fold {k + 1}", bold=True)
    for r in range(len(FOLDS)):
        y = TOP + 122 + r * 58
        if k == 0:
            f.text(X + 18, y + 22, f"Round {r + 1}", anchor="start", bold=True)
        for i in range(n):
            match(x + i % 8 * 12, y + i // 8 * 12 + 4, "score" if k == r else "train", 10)
        if k == r:
            f.rect(x - 6, y - 3, 106, 36, "none", "ink", 2, 3)
for x, role, note in ((X + 18, "train", "four folds"), (X + 240, "score", "one fold, compared with ShuttleSet's labels")):
    y = TOP + HIGH - 30
    match(x, y - 16, role)
    f.text(x + 32, y, role.capitalize(), anchor="start")
    f.note(x + 87, y, note, "start")

# --- output: the matches that count in each score
X3 = X + W2 + GAP + 12
W3 = WIDTH - 8 - X3
f.arrow(8 + W + 2, X - 3, MID)
f.arrow(X + W2 + 2, X3 - 3, MID)
f.panel(X3, OUT, W3, END, "card")
title(X3, W3, "Scores", "matches scored")
STEP = (W3 - 36 + 3) / 24
for i, (name, n, note) in enumerate((("Rally reconstruction", RECONSTRUCTED, f"{COUNT['folds'] - RECONSTRUCTED} without usable video"), ("Next shot", PREDICTED, f"{RECONSTRUCTED - PREDICTED} more with damaged video"), ("Win probability", PREDICTED, "same matches as next shot"))):
    y = OUT + 104 + i * 108
    f.text(X3 + 18, y, name, anchor="start")
    f.text(X3 + W3 - 18, y, str(n), anchor="end", bold=True)
    for k in range(COUNT["folds"]):
        match(X3 + 18 + k % 24 * STEP, y + 12 + k // 24 * STEP, "score" if k < n else "left out", STEP - 3)
    f.note(X3 + 18, y + 12 + 3 * STEP + 16, note, "start")
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
