import json, sys, time
import numpy as np, lightgbm as lgb
from rallychain.tasks import dev_strokes
from rallychain.lgbm_features import build
from rallychain.metrics import evaluate
from rallychain.data import N_TYPES

d = dev_strokes()
tgt = d[d.is_target]
PARAMS = dict(objective="multiclass", num_class=N_TYPES, learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, cat_smooth=10, verbose=-1, num_threads=3, seed=0)
REG = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, lambda_l2=5.0, cat_smooth=50,
           cat_l2=20, min_data_per_group=200, max_cat_threshold=16)
for name in sys.argv[1:] or ["strict", "default", "contact", "leaky"]:
    # name = <feature set>[+noid][+reg]
    t0 = time.time(); fs = name.split("+")[0]
    params = dict(PARAMS, **REG) if "+reg" in name else PARAMS
    X = build(d, fs).loc[tgt.index]
    if "+noid" in name:
        X = X.drop(columns=["hitter", "opponent"])
    y = tgt.y.to_numpy(); folds = tgt.fold.to_numpy(); matches = tgt.match.to_numpy()
    P = np.zeros((len(X), N_TYPES)); iters = []
    for f in range(5):
        tr = folds != f
        # inner early-stopping split: hold out ~10% of the training matches
        tm = np.unique(matches[tr]); rng = np.random.default_rng(f)
        es = np.isin(matches, rng.choice(tm, max(1, len(tm) // 10), replace=False)) & tr
        fit = tr & ~es
        b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 2000,
                      valid_sets=[lgb.Dataset(X[es], y[es])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        iters.append(b.best_iteration)
        P[folds == f] = b.predict(X[folds == f], num_iteration=b.best_iteration)
        if f == 0:
            imp = sorted(zip(b.feature_importance("gain"), X.columns), reverse=True)[:12]
    res = evaluate(P, y, groups=matches)
    res["per_fold_top1"] = [float((P[folds == f].argmax(1) == y[folds == f]).mean()) for f in range(5)]
    res.update(model=f"lgbm_{name}", n_features=X.shape[1], iters=iters, secs=round(time.time() - t0, 1),
               top_gain=[c for _, c in imp])
    print(json.dumps(res), flush=True)
    np.savez_compressed(f"results/oof/lgbm_{name}.npz", P=P, y=y, idx=tgt.index.values)
    with open("results/metrics.jsonl", "a") as fh: fh.write(json.dumps(res) + "\n")
