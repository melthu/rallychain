"""G1 CALLS (shot group x direction): score models on the call target, logged as goal g1call.

    python scripts/eval/calls.py baselines --splits A B
    python scripts/eval/calls.py convert <type_model> --land <mixture_model> --splits A B --seeds 0 1 2
    python scripts/eval/calls.py convert <type_model> --dir <direction_model> ...

convert: P(call) = sum_{type in group} P(type) * P(direction | type). P(direction | type) comes from
the per-type landing mixtures of --land (integrated over the lanes; rallychain/calls.py) or from a
direct direction model's OOF (--dir, P_dir (N,18,3)), or the log-linear blend of both (--land and --dir,
weight fit on the other folds). The 3x3 area comes from the --land mixtures.
baselines: smoothed frequency tables fit on the training folds (no seeds):
  prior          P(call)
  prev           P(call | previous shot type)
  prev+zone      P(call | previous shot type, hitter's 3x3 zone, from-lane)   (backs off to prev)
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from rallychain import calls as C  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import score_g1call  # noqa: E402
from run import oof_path  # noqa: E402

_T = {}


def table(split):
    """Target rows of g1 (same order as dev_strokes index) with call labels and baseline keys."""
    if split not in _T:
        from rallychain.nn.seq import add_frames
        from rallychain.tasks import dev_strokes
        d = add_frames(dev_strokes(split))
        prev = d.groupby("rally_id").y.shift(1).fillna(-1).astype(int)
        t = d[d.is_target].copy()
        lab = C.labels(t)
        for k, v in lab.items():
            t["c_" + k] = v
        t["prev"] = prev.loc[t.index]
        pu, pv = t.player_location_u.to_numpy(float), t.player_location_v.to_numpy(float)
        depth = np.where(pv < 1 / 3, 0, np.where(pv < 2 / 3, 1, 2))  # hitter's own half, v in [0, 1]
        t["zone"] = depth * 3 + C.lane(np.nan_to_num(pu))
        _T[split] = t
    return _T[split]


def freq(keys_tr, y_tr, keys_te, K, prior, alpha):
    """Smoothed P(y | key): (count + alpha * prior) / (n + alpha), prior (N_te, K) per test row."""
    import pandas as pd
    cnt = pd.crosstab(keys_tr, y_tr).reindex(columns=range(K), fill_value=0)
    c = cnt.reindex(keys_te).fillna(0).to_numpy()
    return (c + alpha * prior) / (c.sum(1, keepdims=True) + alpha)


def log(name, split, seed, t, Pc, Pa=None, complexity=1.0, **extra):
    yc, fold = t.c_call.to_numpy(), t.fold.to_numpy()
    s = score_g1call(Pc, yc, fold, Pa, t.c_area.to_numpy() if Pa is not None else None)
    p = oof_path("g1call", name, split, seed)
    np.savez_compressed(p, idx=t.index.to_numpy(), y=yc, fold=fold, P=Pc.astype(np.float32),
                        **({"P_area": Pa.astype(np.float32)} if Pa is not None else {}))
    rec = ledger.append("run", goal="g1call", model=name, split=split, seed=seed, overall=s["overall"],
                        per_fold=s["per_fold"], gates=[], complexity=complexity, oof=p,
                        note="scripts/eval/calls.py (hgckix)", **extra)
    o = s["overall"]
    print(rec["id"], name, split, seed, " ".join(f"{k} {v:.4f}" for k, v in o.items() if isinstance(v, float)),
          flush=True)
    return s


def baselines(splits):
    K = C.G * C.D
    for split in splits:
        t = table(split); yc, fold = t.c_call.to_numpy(), t.fold.to_numpy()
        ya = t.c_area.to_numpy()
        keys = {"prev": t.prev.to_numpy(),
                "prev+zone": (t.prev.astype(str) + "_" + t.zone.astype(str) + "_" + t.c_from_lane.astype(str)).to_numpy()}
        out = {n: (np.zeros((len(t), K)), np.zeros((len(t), 9))) for n in ["prior", "prev", "prev+zone"]}
        for f in np.unique(fold):
            tr = (fold != f) & (yc >= 0); te = fold == f
            for y, k, j in [(yc, K, 0), (ya, 9, 1)]:
                p0 = np.bincount(y[tr], minlength=k) + 1.0; p0 = np.tile(p0 / p0.sum(), (te.sum(), 1))
                out["prior"][j][te] = p0
                p1 = freq(keys["prev"][tr], y[tr], keys["prev"][te], k, p0, alpha=5)
                out["prev"][j][te] = p1
                out["prev+zone"][j][te] = freq(keys["prev+zone"][tr], y[tr], keys["prev+zone"][te], k, p1, alpha=20)
        for n, (Pc, Pa) in out.items():
            log("base_" + n, split, 0, t, Pc, Pa, complexity=0.1)


def _pool(A, B, w):
    L = (1 - w) * np.log(np.clip(A, 1e-12, 1)) + w * np.log(np.clip(B, 1e-12, 1))
    L -= L.max(-1, keepdims=True); E = np.exp(L)
    return E / E.sum(-1, keepdims=True)


DIR_GRID = [(10.0, None, None), (30.0, None, None), (10.0, 30.0, 40.0), (30.0, 30.0, 40.0), (30.0, 100.0, 40.0)]


def adapt_direction(Pdir, t, split):
    """Within-match online adapter (rallychain/tailor, goal-5 thread) on the DIRECTION: per hitter (and
    hitter x previous shot), a shrunk offset on the direction logits fitted on that hitter's EARLIER
    rallies of the match (their directions are known by then), added to P(dir | type) for every type.
    Params per fold picked on the other folds from DIR_GRID."""
    from scipy.special import logsumexp
    from rallychain.tailor.evaluate import load_meta, online_full
    meta = load_meta(split); assert (meta["idx"] == t.index.to_numpy()).all()
    r = np.arange(len(t)); yt = np.minimum(t.y.to_numpy(), 17); ok = t.c_call.to_numpy() >= 0
    yd = np.where(ok, t.c_dir.to_numpy(), 0); fold = t.fold.to_numpy()
    L = np.log(np.clip(Pdir[r, yt], 1e-12, 1))
    L18 = np.concatenate([L, np.full((len(L), 15), -30.0)], 1)  # newton_bias works on 18 columns
    offs, nll = {}, {}
    for prm in DIR_GRID:
        o = online_full(L18, yd, meta, ok, *prm)[:, :3]; offs[prm] = o
        Lt = L + o; Lt -= logsumexp(Lt, 1, keepdims=True); nll[prm] = -Lt[r, yd]
    out = Pdir.copy(); chosen = []
    for f in np.unique(fold):
        tr, te = (fold != f) & ok, fold == f
        prm = min(DIR_GRID, key=lambda p: nll[p][tr].mean()); chosen.append(list(prm))
        Lk = np.log(np.clip(Pdir[te], 1e-12, 1)) + offs[prm][te][:, None, :]
        out[te] = np.exp(Lk - logsumexp(Lk, 2, keepdims=True))
    return out, {"dir_adapter_params": chosen}


def _load_dir(m, split, seed, t):
    """P_dir (N,18,3) of a direction model: its g1dir OOF, else the P_dir saved with a g1 NN run."""
    p = oof_path("g1dir", m, split, seed)
    z = np.load(p if os.path.exists(p) else oof_path("g1", m, split, seed)); o = np.argsort(z["idx"])
    assert (z["idx"][o] == t.index.to_numpy()).all()
    return z["P_dir"][o].astype(np.float64)


def _fit_pool(A, B, t):
    """Log-linear pool of two P(dir | type) sources; weight per fold fit on the other folds by the
    direction log loss at the TRUE type."""
    fold = t.fold.to_numpy(); ytype = np.minimum(t.y.to_numpy(), 17); yd = t.c_dir.to_numpy()
    ok = t.c_call.to_numpy() >= 0; grid = np.linspace(0, 1, 21)
    out = np.zeros_like(B); ws = []
    for f in np.unique(fold):
        tr = (fold != f) & ok; te = fold == f; rt = np.arange(tr.sum())
        ll = [-np.log(_pool(A[tr], B[tr], w)[rt, ytype[tr], yd[tr]]).mean() for w in grid]
        w = float(grid[int(np.argmin(ll))]); ws.append(w)
        out[te] = _pool(A[te], B[te], w)
    return out, ws


def convert(type_model, land, dirm, splits, seeds, adapt_dir=False):
    for split in splits:
        t = table(split); fl = t.c_from_lane.to_numpy(); fold = t.fold.to_numpy()
        for seed in seeds:
            z = np.load(oof_path("g1", type_model, split, seed))
            o = np.argsort(z["idx"]); P = z["P"][o]
            assert (z["idx"][o] == t.index.to_numpy()).all()
            Pdir_land = Pdir_dir = Pa = None
            if land:
                zl = np.load(oof_path("g1", land, split, seed)); ol = np.argsort(zl["idx"])
                assert (zl["idx"][ol] == t.index.to_numpy()).all()
                mix = zl["land_mix"][ol].astype(np.float64)
                Pdir_land = np.einsum("ntl,nld->ntd", C.lane_given_type(mix), C.lane_to_dir_matrix(fl))
                Pa = C.area_from_types(P, mix)
            ws = []
            if dirm:  # one direction model, or two joined by "+" (pooled, weight fit on the other folds)
                srcs = [_load_dir(m, split, seed, t) for m in dirm.split("+")]
                Pdir_dir = srcs[0]
                if len(srcs) == 2:
                    Pdir_dir, ws = _fit_pool(srcs[0], srcs[1], t)
            if Pdir_land is not None and Pdir_dir is not None:
                Pdir, ws2 = _fit_pool(Pdir_land, Pdir_dir, t); ws = [ws, ws2] if ws else ws2
                name = f"calls:{type_model}|land={land}|dir={dirm}"
            elif Pdir_dir is not None:
                Pdir = Pdir_dir; name = f"calls:{type_model}|dir={dirm}"
            else:
                Pdir = Pdir_land; name = f"calls:{type_model}|land={land}"
            extra = {}
            if adapt_dir:
                Pdir, extra = adapt_direction(Pdir, t, split)
                name += "|dir_online"
            log(name, split, seed, t, C.calls_from_dir(P, Pdir), Pa, complexity=5.5 + (0.5 if adapt_dir else 0),
                dir_weights=ws, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baselines", "convert"])
    ap.add_argument("type_model", nargs="?")
    ap.add_argument("--land"); ap.add_argument("--dir")
    ap.add_argument("--adapt-dir", action="store_true", help="within-match online adapter on the direction")
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    if a.what == "baselines":
        baselines(a.splits)
    else:
        convert(a.type_model, a.land, a.dir, a.splits, a.seeds, a.adapt_dir)


if __name__ == "__main__":
    main()
