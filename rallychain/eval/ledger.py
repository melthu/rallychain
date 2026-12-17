"""results/ledger.jsonl: one JSON line per event, append-only, committed to git.

kinds
  run        one model x split x seed scored by a goal's scorer (per-fold + overall metrics, gates)
  baseline   names the starting incumbent of a goal
  decision   the accept rule's verdict on candidate vs incumbent (accepted -> new incumbent)
  canary     a canary check (models fit on all 72 tuning matches, scored on the 8 canary matches)

Nothing is ever edited or deleted: a rerun is a new line. The incumbent of a goal is the latest
baseline or accepted decision.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEDGER = os.environ.get("RALLYCHAIN_LEDGER", os.path.join(ROOT, "results", "ledger.jsonl"))


def _git() -> dict:
    try:
        sha = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--", "rallychain", "scripts"],
                                             text=True).strip())
        return {"sha": sha, "dirty": dirty}
    except Exception:
        return {"sha": None, "dirty": None}


def append(kind: str, **rec) -> dict:
    rec = {"id": uuid.uuid4().hex[:10], "kind": kind,
           "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git": _git(), **rec}
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    return rec


def read(kind: str | None = None, goal: str | None = None) -> list[dict]:
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return [r for r in rows if (kind is None or r["kind"] == kind) and (goal is None or r.get("goal") == goal)]


def runs(goal: str, model: str, split: str) -> dict[int, dict]:
    """Latest run per seed of one model on one split."""
    out = {}
    for r in read("run", goal):
        if r["model"] == model and r["split"] == split:
            out[r["seed"]] = r
    return out


def incumbent(goal: str) -> str | None:
    inc = None
    for r in read(goal=goal):
        if r["kind"] == "baseline" or (r["kind"] == "decision" and r["accepted"]):
            inc = r["model"] if r["kind"] == "baseline" else r["candidate"]
    return inc


def accepted_since_canary(goal: str | None = None) -> int:
    """Accepted changes (all goals, or one) since the last canary check."""
    n = 0
    for r in read(goal=goal) if goal else read():
        if r["kind"] == "decision" and r["accepted"]:
            n += 1
        elif r["kind"] == "canary":
            n = 0
    return n
