"""Score mel's review answers against each batch's pass rule.

Usage: python scripts/review/score.py answers.jsonl [--batches review/batches] [--keys review/keys]
answers.jsonl = the review page's `answers` collection, one document per line, as Claude exports it
with db_list/db_query (each line {"id":..., "data": {...}}) or plain answer objects.
Blind checks (G3 spot-the-fake) keep their truth in review/keys/<batch>.json ({item_id: "real"|"fake"}),
never in the batch the page loads.
"""
import argparse, collections, glob, json, math, os


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def load_answers(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        o = json.loads(line); a = o.get("data", o)
        if a.get("batch") and a.get("item"):
            out[(a["batch"], a["item"])] = a
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("answers")
    ap.add_argument("--batches", default="review/batches"); ap.add_argument("--keys", default="review/keys")
    ap.add_argument("--json", action="store_true", help="print one JSON line per batch instead of text")
    a = ap.parse_args()
    ans = load_answers(a.answers)
    for f in sorted(glob.glob(os.path.join(a.batches, "*.json"))):
        if f.endswith("index.json"):
            continue
        B = json.load(open(f)); rule = B.get("pass_rule", {})
        got = [(it, ans.get((B["id"], it["id"]))) for it in B["items"]]
        done = [(it, x) for it, x in got if x and x.get("answer")]
        if not done:
            continue
        res = dict(batch=B["id"], check=B["check"], answered=len(done), items=len(B["items"]))
        if B["kind"] == "realfake":
            key = json.load(open(os.path.join(a.keys, B["id"] + ".json")))
            k = sum(x["answer"] == key[it["id"]] for it, x in done)
        else:
            k = sum(x["answer"] == rule.get("answer") for it, x in done)
        n = len(done); lo, hi = wilson(k, n)
        res.update(k=k, rate=k / n, ci95=[round(lo, 3), round(hi, 3)])
        if "at_least" in rule:
            res["pass"] = k / n >= rule["at_least"]; res["target"] = ">= %.0f%%" % (100 * rule["at_least"])
        elif "at_most" in rule:
            res["pass"] = k / n <= rule["at_most"]; res["target"] = "<= %.0f%%" % (100 * rule["at_most"])
        res["complete"] = n == len(B["items"])
        res["revealed_before_answer"] = sum(bool(x.get("revealed")) for _, x in done)
        if B["kind"] == "topk":  # diagnostics: which predicted shot types mel flags, and does it track the model's hit rate
            res["flagged_types"] = collections.Counter(t for _, x in done for t in x.get("flags", [])).most_common()
            hit = [(it["truth"]["rank"] <= 3, x["answer"] == rule.get("answer")) for it, x in done if it.get("truth")]
            if hit:
                res["plausible_when_actual_in_top3"] = _rate([p for h, p in hit if h])
                res["plausible_when_actual_not_in_top3"] = _rate([p for h, p in hit if not h])
        res["notes"] = [(it["id"], x["note"]) for it, x in done if x.get("note")]
        if a.json:
            print(json.dumps(res, ensure_ascii=False))
        else:
            verdict = "PASS" if res.get("pass") else "FAIL" if "pass" in res else ""
            print(f"{B['id']} ({B['check']}): {k}/{n} = {k / n:.0%} (95% CI {lo:.0%}-{hi:.0%}), target {res.get('target', '-')}"
                  f" -> {verdict}{'' if res['complete'] else ' (incomplete: %d/%d answered)' % (n, len(B['items']))}")
            for kk in ("flagged_types", "plausible_when_actual_in_top3", "plausible_when_actual_not_in_top3", "revealed_before_answer"):
                if kk in res:
                    print(f"  {kk}: {res[kk]}")
            for i, t in res["notes"]:
                print(f"  note {i}: {t}")


def _rate(v):
    return None if not v else f"{sum(v)}/{len(v)} = {sum(v) / len(v):.0%}"


if __name__ == "__main__":
    main()
