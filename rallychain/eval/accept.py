"""The hillclimb accept rule (board section 12, Dec 17). Parameters live in spec.json "accept_rule".

For a goal's primary metric, per fold f: gain_f = (incumbent_f - candidate_f) if lower is better,
else (candidate_f - incumbent_f), each side averaged over its seeds first. Then on split A:
  * mean gain > min_gain_se x SE, SE = sd(gain_f) / sqrt(n_folds)
  * gain_f > 0 on >= min_folds_better folds
  * both models have >= `seeds` seeds on the split
and on the reshuffled split B (second_split_rule "same_sign_and_1se"): mean gain > 1 SE.
Tie (candidate not shown better): the candidate still wins if it is simpler (lower `complexity`)
and the incumbent is not shown better by the same rule; otherwise the incumbent stays.
"""
from __future__ import annotations

import numpy as np

from . import ledger
from .scorers import spec


def fold_gains(goal: str, cand: str, inc: str, split: str, metric: str | None = None):
    g = spec()["goals"][goal]
    metric = metric or g["primary"]
    rc, ri = ledger.runs(goal, cand, split), ledger.runs(goal, inc, split)
    if not rc or not ri:
        return None, len(rc), len(ri)
    c = np.mean([r["per_fold"][metric] for r in rc.values()], 0)
    i = np.mean([r["per_fold"][metric] for r in ri.values()], 0)
    gain = (i - c) if g["lower_is_better"] else (c - i)
    return gain, len(rc), len(ri)


def _stats(gain):
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    return {"mean": float(gain.mean()), "se": float(se), "folds_better": int((gain > 0).sum()),
            "per_fold": [float(x) for x in gain]}


def _passes(st, k_se, min_folds):
    return st["mean"] > k_se * st["se"] and st["folds_better"] >= min_folds


def decide(goal: str, cand: str, inc: str | None = None, complexity: dict | None = None,
           log: bool = True) -> dict:
    rule = spec()["accept_rule"]
    inc = inc or ledger.incumbent(goal)
    assert inc, f"no incumbent for {goal}: log a baseline first"
    gA, ncA, niA = fold_gains(goal, cand, inc, "A")
    gB, ncB, niB = fold_gains(goal, cand, inc, rule["second_split"])
    out = {"goal": goal, "candidate": cand, "incumbent": inc, "metric": spec()["goals"][goal]["primary"],
           "seeds": {"candidate_A": ncA, "incumbent_A": niA, "candidate_B": ncB, "incumbent_B": niB}}
    missing = [k for k, v in out["seeds"].items() if v < rule["seeds"]]
    if missing or gA is None or gB is None:
        out.update(accepted=False, reason=f"not enough seeds/runs: {missing}")
    else:
        sA, sB = _stats(gA), _stats(gB)
        out.update(split_A=sA, split_B=sB)
        better = _passes(sA, rule["min_gain_se"], rule["min_folds_better"]) and \
            sB["mean"] > rule["second_split_min_gain_se"] * sB["se"]
        worse = _passes({**sA, "mean": -sA["mean"], "folds_better": len(gA) - sA["folds_better"]},
                        rule["min_gain_se"], rule["min_folds_better"])
        cx = complexity or {}
        simpler = cand in cx and inc in cx and cx[cand] < cx[inc]
        if better:
            out.update(accepted=True, reason="better on A (>2 SE, >=4/5 folds) and B agrees")
        elif simpler and not worse:
            out.update(accepted=True, reason="tie, candidate is simpler")
        else:
            out.update(accepted=False, reason="incumbent better" if worse else "tie, incumbent kept")
    out["complexity"] = complexity
    if log:
        ledger.append("decision", **out)
        n = ledger.accepted_since_canary(goal)
        out["canary_due"] = n >= rule["canary_every_accepts"]
    return out
