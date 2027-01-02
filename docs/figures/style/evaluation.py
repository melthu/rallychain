"""Figure: how the 94 matches are split and scored. Counts come from splits/. python3 evaluation.py OUT"""
import csv
import os
import sys
from collections import Counter

from kit import GAP, TEXT, TITLE, WIDTH, Fig

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "splits")
read = lambda name: list(csv.DictReader(open(os.path.join(SPLITS, name + ".csv"))))
TEST, CANARY = ({m["match"] for m in read(k + "_matches")} for k in ("test", "canary"))
MATCHES = sorted(read("matches"), key=lambda m: m["date"])
ROLE = ["test" if m["match"] in TEST else "canary" if m["match"] in CANARY else "folds" for m in MATCHES]
COUNT = Counter(ROLE)
FOLDS = [n for _, n in sorted(Counter(m["fold_a"] for m in read("folds")).items())]
assert sum(FOLDS) == COUNT["folds"] and ROLE[-COUNT["test"]:] == ["test"] * COUNT["test"]      # the test matches are the newest
RECONSTRUCTED, PREDICTED = 69, 67             # matches in the stroke file, and without the two flagged damaged_clip (scripts/eval/retrain_call.sh, PR 29)

HIGH = 450
f = Fig("evaluation", f"{len(MATCHES)} matches are split whole. The {COUNT['test']} newest are the test set, {COUNT['canary']} are canary matches, and {COUNT['folds']} are in five folds. In each of five rounds the models train on four folds and are scored on the fifth, so every match is scored once. Rally reconstruction is scored on {RECONSTRUCTED} of them, next shot and win probability on {PREDICTED}.", HIGH + 16)
TOP = 8


def cell(x, y, role, w=22, h=22):
    if role == "canary":
        f.rect(x + .8, y + .8, w - 1.6, h - 1.6, "plain", "inputedge", 1.6, 3)
    else:
        f.rect(x, y, w, h, {"folds": "floorfade", "test": "gray", "scored": "floor", "train": "floorfade"}[role], radius=3)


# --- all matches, oldest first
W = 372
f.panel(8, TOP, W, HIGH, "input", f"{len(MATCHES)} matches", "oldest to newest, never split")
for i, role in enumerate(ROLE):
    cell(28 + i % 12 * 28, TOP + 84 + i // 12 * 28, role)
for i, (role, name, note) in enumerate((("folds", f"{COUNT['folds']} in five folds", "training and scores"), ("canary", f"{COUNT['canary']} canary", "to check overfitting"), ("test", f"{COUNT['test']} test", "locked for the final test"))):
    y = TOP + 348 + i * 34
    cell(28, y - 16, role)
    f.text(60, y, name, anchor="start", bold=True)
    f.note(204, y, note, "start")

# --- five rounds
X = 8 + W + GAP + 12
W2, LEFT, UNIT = 640, 96, 6.9
f.panel(X, TOP, W2, HIGH, "green", "Cross-validation", "train on four folds, score the fifth")
start, at = [], X + LEFT
for n in FOLDS:
    start.append(at)
    at += n * UNIT + 8
for k, n in enumerate(FOLDS):
    f.text(start[k] + n * UNIT / 2, TOP + 104, f"Fold {k + 1}", bold=True)
    f.note(start[k] + n * UNIT / 2, TOP + 124, f"{n} matches")
ROWS = [TOP + 142 + i * 48 for i in range(len(FOLDS))]
for r, y in enumerate(ROWS):
    f.text(X + 18, y + 21, f"Round {r + 1}", anchor="start")
    for k, n in enumerate(FOLDS):
        f.rect(start[k], y, n * UNIT, 30, "floor" if k == r else "floorfade", radius=4)
        f.text(start[k] + n * UNIT / 2, y + 21, "score" if k == r else "train", 16, bold=k == r, color="white" if k == r else "black")
f.note(X + 18, TOP + HIGH - 22, "every round trains the models again", "start")

# --- scores
X3 = X + W2 + GAP + 12
W3 = WIDTH - 8 - X3
f.arrow(8 + W + 2, X - 3, TOP + HIGH / 2)
f.arrow(X + W2 + 2, X3 - 3, TOP + HIGH / 2)
f.panel(X3, TOP, W3, HIGH, "card", "Scores", "each match scored in one round")
for i, (name, n, note) in enumerate((("Rally reconstruction", RECONSTRUCTED, f"{COUNT['folds'] - RECONSTRUCTED} without usable video"), ("Next shot", PREDICTED, f"{RECONSTRUCTED - PREDICTED} more with damaged video"), ("Win probability", PREDICTED, "same matches"))):
    y = TOP + 130 + i * 100
    f.text(X3 + 18, y, name, anchor="start", bold=True)
    f.text(X3 + 18, y + 26, f"{n} matches", anchor="start")
    f.note(X3 + 18, y + 48, note, "start")
f.save(sys.argv[1] if len(sys.argv) > 1 else ".")
