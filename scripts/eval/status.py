"""Print the harness state: per goal the incumbent, every logged model's split-A metrics
(mean over seeds), its gates, and how many accepted changes until the next canary check.

    python scripts/eval/status.py [--md results/eval_status.md]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.accept import fold_gains  # noqa: E402
from rallychain.eval.scorers import check_gates, spec  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--md")
a = ap.parse_args()
S = spec(); lines = []
for goal, g in S["goals"].items():
    rows = ledger.read("run", goal)
    inc = ledger.incumbent(goal)
    lines.append(f"\n## {goal.upper()} {g['name']}  (primary: {g['primary']}, "
                 f"{'lower' if g['lower_is_better'] else 'higher'} is better)")
    if not rows:
        lines.append("\nNo runs logged yet: scorer and interface only.")
        continue
    lines.append(f"\nIncumbent: **{inc}**. Accepted changes since last canary: "
                 f"{ledger.accepted_since_canary(goal)} / {S['accept_rule']['canary_every_accepts']}\n")
    models = list(dict.fromkeys(r["model"] for r in rows))
    mets = list(dict.fromkeys(k for r in rows for k, v in r["overall"].items() if isinstance(v, float)))
    lines.append("| model | split | seeds | " + " | ".join(mets) + " | gates passed |")
    lines.append("|---" * (len(mets) + 4) + "|")
    for m in models:
        for split in ("A", "B"):
            rs = ledger.runs(goal, m, split)
            if not rs:
                continue
            ov = {k: float(np.mean([r["overall"][k] for r in rs.values() if k in r["overall"]]))
                  for k in mets if any(k in r["overall"] for r in rs.values())}
            extra = {}
            for gate in g["gates"]:
                if gate["metric"] == "folds_better_than_ref":
                    gain, *_ = fold_gains(goal, m, gate["ref"], split)
                    extra["folds_better_than_ref"] = None if gain is None or m == gate["ref"] else int((gain > 0).sum())
            gs = check_gates(goal, ov, extra)
            passed = f"{sum(x['pass'] is True for x in gs)}/{len(gs)}" + \
                (f" ({sum(x['pass'] is None for x in gs)} not measured)" if any(x['pass'] is None for x in gs) else "")
            lines.append(f"| {m} | {split} | {len(rs)} | " + " | ".join(
                f"{ov[k]:.4f}" if k in ov else "" for k in mets) + f" | {passed} |")
    for c in ledger.read("canary", goal)[-3:]:
        lines.append(f"\nCanary {c['time'][:10]} {c['model']}: {g['primary']} {c['canary'][g['primary']]:.4f} vs CV "
                     f"{c['cv_mean']:.4f} -> {'FLAG' if c['flag'] else 'ok'}")
txt = "# Eval harness status\n" + "\n".join(lines) + "\n"
print(txt)
if a.md:
    open(a.md, "w").write(txt)
