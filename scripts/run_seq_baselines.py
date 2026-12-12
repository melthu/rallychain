"""5-fold CV (by match, dev matches only) for majority, Markov and HMM baselines.
Saves out-of-fold probabilities to results/oof/<model>.npz and metrics to results/metrics.jsonl."""
import json, sys, time
import numpy as np
from rallychain.tasks import dev_strokes
from rallychain.markov import Markov
from rallychain.hmm import HMM
from rallychain.metrics import evaluate
from rallychain.data import N_TYPES

d = dev_strokes()
tgt = d[d.is_target]
which = sys.argv[1:] or ["majority", "markov1", "markov2", "hmm4", "hmm8", "hmm16", "hmm32"]


def make(name):
    if name == "markov1": return Markov(1)
    if name == "markov2": return Markov(2)
    if name.startswith("hmm"): k = int(name[3:]); return HMM(k, n_init=3 if k <= 16 else 1)


for name in which:
    t0 = time.time()
    P = np.zeros((len(d), N_TYPES))
    for f in range(5):
        tr, te = d[d.fold != f], d[d.fold == f]
        if name == "majority":
            prior = np.bincount(tr[tr.is_target].y, minlength=N_TYPES) + 1.0
            P[te.index] = prior / prior.sum(); continue
        model = make(name).fit([g.y.to_numpy() for _, g in tr.groupby("rally_id", sort=False)])
        for _, g in te.groupby("rally_id", sort=False):
            if len(g) > 1:
                P[g.index[1:]] = model.predict_seq(g.y.to_numpy())
    Pt, y = P[tgt.index], tgt.y.to_numpy()
    res = evaluate(Pt, y, groups=tgt.match.to_numpy())
    res["per_fold_top1"] = [float((Pt[tgt.fold.values == f].argmax(1) == y[tgt.fold.values == f]).mean()) for f in range(5)]
    res.update(model=name, secs=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    np.savez_compressed(f"results/oof/{name}.npz", P=Pt, y=y, idx=tgt.index.values)
    with open("results/metrics.jsonl", "a") as fh: fh.write(json.dumps(res) + "\n")
