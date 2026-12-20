"""Out-of-fold predictions of the current best next-shot model (D = C memory + LightGBM blend)
for every target stroke of one CV fold, with the landing mixture for all 18 types.

Usage: python scripts/review/predict_fold.py --fold 0 --out results/review/fold0.npz
Trains on the other four folds only (same inner early-stopping split as run_nn / run_lgbm),
so every prediction is for a match the model never saw.
"""
import argparse, os, sys
import numpy as np, torch, lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.lgbm_features import build  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402
from run_nn import CONFIGS, load_rallies, run_fold, batches  # noqa: E402
# same LightGBM settings as scripts/run_lgbm.py ("contact+reg"); copied because that script runs on import
PARAMS = dict(objective="multiclass", num_class=N_TYPES, learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, cat_smooth=10, verbose=-1, num_threads=3, seed=0)
REG = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, lambda_l2=5.0, cat_smooth=50,
           cat_l2=20, min_data_per_group=200, max_cat_threshold=16)

ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--out", default="results/review/fold0.npz"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--weight", type=float, default=0.5)  # net weight; came out 0.5 on every fold in PR #5
a = ap.parse_args(); f = a.fold
torch.set_num_threads(a.threads)

# --- LightGBM, at contact + reg
d = dev_strokes(); tgt = d[d.is_target]
X = build(d, "contact").loc[tgt.index]
y = tgt.y.to_numpy(); folds = tgt.fold.to_numpy(); matches = tgt.match.to_numpy()
tr = folds != f
tm = np.unique(matches[tr]); rng = np.random.default_rng(f)
es = np.isin(matches, rng.choice(tm, max(1, len(tm) // 10), replace=False)) & tr
bst = lgb.train(dict(PARAMS, **REG, num_threads=a.threads), lgb.Dataset(X[tr & ~es], y[tr & ~es]), 2000,
                valid_sets=[lgb.Dataset(X[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
te = folds == f
Pl = bst.predict(X[te], num_iteration=bst.best_iteration); idx_l = tgt.index.values[te]
print("lgbm top1", (Pl.argmax(1) == y[te]).mean(), flush=True)

# --- C memory network
rs = load_rallies(); match_ids = {}
for r in rs:
    if r.match not in match_ids:
        match_ids[r.match] = (len(match_ids), sorted(set(r.hitter) | set(r.opponent))[0])
g, ep, _, model, pids = run_fold(CONFIGS["C_memory"], rs, f, 0, match_ids)
print("net top1", (g["P"].argmax(1) == g["y"]).mean(), "epochs", ep, flush=True)
# landing mixture for every type at every target
test = [r for r in rs if r.fold == f]
LW, MU, SG, IDX = [], [], [], []
model.eval()
with torch.no_grad():
    for sub, b in batches(test, 128, None, True, match_ids, pids, shuffle=False):
        _, h = model.predict(b); m = b["y"] >= 0; hm = h[m]; n = hm.shape[0]
        lw, mu, sg = model.head.mixture(hm.unsqueeze(1).expand(-1, N_TYPES, -1), torch.arange(N_TYPES).expand(n, N_TYPES))
        LW.append(lw.numpy()); MU.append(mu.numpy()); SG.append(sg.numpy())
        IDX.append(np.concatenate([r.idx[np.where(r.is_target)[0]] for r in sub]))
IDX = np.concatenate(IDX); assert (IDX == g["idx"]).all()
o = np.argsort(IDX); Pn = g["P"][o]; IDX = IDX[o]
LW, MU, SG = (np.concatenate(x)[o] for x in (LW, MU, SG))
ol = np.argsort(idx_l); Pl = Pl[ol]; assert (idx_l[ol] == IDX).all()
L = a.weight * np.log(np.clip(Pn, 1e-9, 1)) + (1 - a.weight) * np.log(np.clip(Pl, 1e-9, 1))
P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
yy = d.loc[IDX, "y"].to_numpy()
print("blend top1 %.3f top3 %.3f" % ((P.argmax(1) == yy).mean(), (np.argsort(-P, 1)[:, :3] == yy[:, None]).any(1).mean()))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez_compressed(a.out, idx=IDX, P=P, P_net=Pn, P_lgbm=Pl, land_logw=LW, land_mu=MU, land_sig=SG, y=yy, fold=f)
