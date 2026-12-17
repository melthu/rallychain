"""Synthetic checks of every scorer, the accept rule and the test lock (seconds, no data needed
except the lock check). Run after any change to rallychain/eval/:

    python scripts/eval/selftest.py
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ["RALLYCHAIN_LEDGER"] = os.path.join(tempfile.mkdtemp(), "ledger.jsonl")
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.accept import decide  # noqa: E402
from rallychain.eval import scorers as S  # noqa: E402

rng = np.random.default_rng(0)
fold = np.repeat(np.arange(5), 200)

# G1: perfect vs uniform
y = rng.integers(0, 18, 1000)
P = np.eye(18)[y] * 0.9 + 0.1 / 18
r = S.score_g1(P, y, fold)["overall"]; assert r["top1"] == 1 and r["nll"] < 0.2
r = S.score_g1(np.full((1000, 18), 1 / 18), y, fold)["overall"]; assert abs(r["nll"] - np.log(18)) < 1e-9

# G2: calibrated informative vs coin flip
p = rng.random(1000); yb = (rng.random(1000) < p).astype(int)
r = S.score_g2(p, yb, fold)["overall"]; assert r["auc"] > 0.7 and r["ece"] < 0.05
assert abs(S.score_g2(np.full(1000, .5), yb, fold)["overall"]["logloss"] - np.log(2)) < 1e-9

# G3 stub interface
r = S.score_g3(np.log(np.full(1000, .3)), fold, {"rally_len_mean": 10, "error_rate": .3, "shot_mix": {"smash": .2}},
               {"rally_len_mean": 10.1, "error_rate": .31, "shot_mix": {"smash": .19}}, 0.55, 3.5)["overall"]
assert abs(r["sim_nll"] + np.log(.3)) < 1e-9 and r["max_stat_gap_pts"] < 2

# G4: identical halves -> perfect re-ID
X = rng.normal(size=(30, 8))
r = S.score_g4(X, X + rng.normal(scale=.05, size=X.shape), np.arange(30), np.arange(30) % 3, np.arange(30) % 3)["overall"]
assert r["reid_top5"] == 1 and r["split_half_r"] > .9 and r["ari"] == 1

# G5 stub interface: tailoring helps everyone a little
pl = rng.integers(0, 10, 1000); nm = (pl % 9) + 1
r = S.score_g5(np.full(1000, 1.3), np.full(1000, 1.28), pl, nm, fold)["overall"]
assert r["frac_players_gain"] == 1 and abs(r["mean_nll_gain"] - .02) < 1e-9

# G6: one exact stroke, one off by 5 frames (miss), one wrong type
gold = [{"fold": 0, "strokes": [{"frame": 10, "hitter": 0, "type": 1}, {"frame": 40, "hitter": 1, "type": 2},
                                {"frame": 70, "hitter": 0, "type": 3}]}]
pred = [{"strokes": [{"frame": 11, "hitter": 0, "type": 1}, {"frame": 45, "hitter": 1, "type": 2},
                     {"frame": 70, "hitter": 0, "type": 4}]}]
r = S.score_g6(pred, gold)["overall"]
assert abs(r["hit_f1"] - 2 * 2 / 6) < 1e-9 and abs(r["stroke_f1"] - 2 / 6) < 1e-9

# Accept rule: clear gain accepted, noise rejected, tie -> simpler
def log(model, base, split, cx):
    for s in range(3):
        ledger.append("run", goal="g1", model=model, split=split, seed=s, complexity=cx,
                      overall={}, per_fold={"nll": list(base + rng.normal(scale=.001, size=5))})
for sp in "AB":
    log("inc", np.full(5, 1.30), sp, 2); log("good", np.full(5, 1.28), sp, 3)
    log("same_simpler", np.full(5, 1.30), sp, 1); log("same_bigger", np.full(5, 1.30), sp, 5)
ledger.append("baseline", goal="g1", model="inc")
assert decide("g1", "good", "inc", {"good": 3, "inc": 2}, log=False)["accepted"]
assert not decide("g1", "same_bigger", "inc", {"same_bigger": 5, "inc": 2}, log=False)["accepted"]
assert decide("g1", "same_simpler", "inc", {"same_simpler": 1, "inc": 2}, log=False)["accepted"]
assert not decide("g1", "inc", "good", {"good": 3, "inc": 2}, log=False)["accepted"]
for _ in range(10):
    out = decide("g1", "good", "inc", log=True)
assert out["canary_due"] and ledger.incumbent("g1") == "good"

# Test lock: the loader refuses the test set without the unlock
from rallychain.data import load_strokes  # noqa: E402
try:
    load_strokes(include_test=True); raise SystemExit("test lock FAILED")
except AssertionError:
    pass
print("selftest ok")
