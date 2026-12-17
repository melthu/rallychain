"""Apply the accept rule to a candidate vs the goal's incumbent and log the decision.

    python scripts/eval/compare.py g1 blend_nn_C_memory+lgbm_contact
    python scripts/eval/compare.py g1 cand --incumbent lgbm_contact --dry-run
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.accept import decide  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("goal"); ap.add_argument("candidate")
ap.add_argument("--incumbent")
ap.add_argument("--dry-run", action="store_true", help="print the verdict without logging it")
a = ap.parse_args()
inc = a.incumbent or ledger.incumbent(a.goal)
cx = {m: (ledger.runs(a.goal, m, "A") or {0: {}}).popitem()[1].get("complexity") for m in (a.candidate, inc)}
cx = {k: v for k, v in cx.items() if v is not None}
out = decide(a.goal, a.candidate, inc, complexity=cx, log=not a.dry_run)
print(json.dumps(out, indent=1))
if out.get("canary_due"):
    print(f"\n*** {a.goal}: 10 accepted changes since the last canary check: run scripts/eval/canary_check.py {a.goal}")
