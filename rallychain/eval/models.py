"""Model adapters: the one thing a new model must provide to enter the harness.

    fit_predict(d, test_fold, seed, threads) -> dict

d is a goal's table for one split with a `fold` column; the adapter trains on rows with
fold != test_fold (it may hold out part of them for early stopping) and predicts rows with
fold == test_fold. The canary check calls the same function with the 8 canary matches as
fold -1, so every registered model gets a canary check for free.

Returned keys: "idx" (row ids in d), "y", and the goal's prediction ("P" for G1, "p" for G2),
optionally "land_err_m" (G1).
`complexity` is a rough size used only to break ties (simpler wins); keep it comparable within a goal.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY: dict[str, "Model"] = {}


class Model:
    def __init__(self, name, goal, fn, complexity, note=""):
        self.name, self.goal, self.fn, self.complexity, self.note = name, goal, fn, complexity, note
        REGISTRY[name] = self

    def fit_predict(self, d, test_fold, seed, threads=4):
        return self.fn(d, test_fold, seed, threads)


def _inner_es(matches_tr, test_fold):
    """Same inner early-stopping split as run_lgbm.py / run_nn.py: ~10% of training matches."""
    tm = np.unique(matches_tr)
    rng = np.random.default_rng(test_fold if test_fold >= 0 else 1000)
    return set(rng.choice(tm, max(1, len(tm) // 10), replace=False))


# ---------- G1 ----------

def _lgbm_contact(d, test_fold, seed, threads):
    import lightgbm as lgb
    from rallychain.data import N_TYPES
    from rallychain.lgbm_features import PARAMS, REG, build
    params = dict(PARAMS, **REG, seed=seed, num_threads=threads)
    tgt = d[d.is_target]
    X = build(d, "contact").loc[tgt.index]
    y, fold, matches = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
    tr, te = fold != test_fold, fold == test_fold
    es = np.isin(matches, list(_inner_es(matches[tr], test_fold))) & tr
    fit = tr & ~es
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 2000, valid_sets=[lgb.Dataset(X[es], y[es])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    P = b.predict(X[te], num_iteration=b.best_iteration)
    assert P.shape[1] == N_TYPES
    return {"idx": tgt.index.to_numpy()[te], "y": y[te], "P": P}


_NN_CACHE: dict = {}


def _nn(config):
    def fn(d, test_fold, seed, threads):
        import torch
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_nn  # noqa: E402
        from rallychain.nn.seq import build_rallies
        torch.set_num_threads(threads)
        cfg = dict(run_nn.CONFIGS[config])
        key = (id(d), len(d), cfg.get("extra"))
        if key not in _NN_CACHE:
            _NN_CACHE.clear()
            extra = None
            if cfg.get("extra"):
                from rallychain.lgbm_fe import nn_extra
                extra = nn_extra(d, cfg["extra"])
            rs = build_rallies(d, extra)
            mids = {}
            for r in rs:
                if r.match not in mids:
                    mids[r.match] = (len(mids), sorted(set(r.hitter) | set(r.opponent))[0])
            _NN_CACHE[key] = (rs, mids)
        rs, mids = _NN_CACHE[key]
        cfg.pop("extra", None)
        cfg["n_ctx"] = rs[0].ctx.shape[1]
        g, *_ = run_nn.run_fold(cfg, rs, test_fold, seed, mids)
        lk = ~np.isnan(g["land_true"][:, 0])
        err = np.full(len(g["y"]), np.nan)
        err[lk] = run_nn.land_err(g["land_mean"][lk], g["land_true"][lk]) / 100.0
        return {"idx": g["idx"], "y": g["y"], "P": g["P"], "land_err_m": err, "land_mix": g["land_mix"],
                "land_true": g["land_true"].astype(np.float32), **({"P_dir": g["P_dir"]} if "P_dir" in g else {})}
    return fn


# ---------- G2 ----------

def _value_lgbm(d, test_fold, seed, threads):
    import lightgbm as lgb
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_value import P as VP  # noqa: E402
    from rallychain.value import STATE, design
    X = design(d, STATE)
    tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
    M = lgb.LGBMClassifier(**VP, random_state=seed, n_jobs=threads).fit(X[tr], d.win.to_numpy()[tr])
    return {"idx": d.index.to_numpy()[te], "y": d.win.to_numpy()[te], "p": M.predict_proba(X[te])[:, 1],
            "to_end": d.to_end.to_numpy()[te]}


Model("lgbm_contact", "g1", _lgbm_contact, complexity=1,
      note="LightGBM on raw fields of strokes <= t + contact positions (run_lgbm.py contact+reg)")
Model("nn_C_memory", "g1", _nn("C_memory"), complexity=3,
      note="Transformer + match memory (run_nn.py C_memory)")
Model("value_lgbm", "g2", _value_lgbm, complexity=1,
      note="V(state) LightGBM, no player ids (run_value.py 'V state (main)')")
_FE_CACHE: dict = {}


def _lgbm_fe(blocks, params=None, n_lags=3, player=0):
    """LightGBM on contact fields + engineered blocks (rallychain/lgbm_fe.py)."""
    def fn(d, test_fold, seed, threads):
        import lightgbm as lgb
        from rallychain.data import N_TYPES
        from rallychain.lgbm_features import PARAMS, REG
        from rallychain.lgbm_fe import build_fe
        prm = {**PARAMS, **REG, **(params or {}), "seed": seed, "num_threads": threads}
        key = (id(d), len(d), tuple(blocks), n_lags)
        if key not in _FE_CACHE:
            _FE_CACHE.clear()
            _FE_CACHE[key] = build_fe(d, blocks, "contact", n_lags)
        tgt = d[d.is_target]
        X = _FE_CACHE[key].loc[tgt.index]
        y, fold, matches = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
        tr, te = fold != test_fold, fold == test_fold
        if player:  # fold-dependent: built from this fold's training matches only
            from rallychain.lgbm_fe import player_block
            X = pd.concat([X, player_block(d, set(matches[tr]), tau=player).loc[tgt.index]], axis=1)
        es = np.isin(matches, list(_inner_es(matches[tr], test_fold))) & tr
        fit = tr & ~es
        b = lgb.train(prm, lgb.Dataset(X[fit], y[fit]), 4000, valid_sets=[lgb.Dataset(X[es], y[es])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        P = b.predict(X[te], num_iteration=b.best_iteration)
        assert P.shape[1] == N_TYPES
        return {"idx": tgt.index.to_numpy()[te], "y": y[te], "P": P}
    return fn


for _b in [("frame",), ("rally",), ("memory",), ("tempo",), ("frame", "rally", "memory"),
           ("frame", "rally", "memory", "tempo")]:
    Model("lgbm_fe_" + "+".join(_b), "g1", _lgbm_fe(_b), complexity=1 + 0.1 * len(_b),
          note=f"LightGBM contact + engineered blocks {_b} (rallychain/lgbm_fe.py)")
# Composite (blend) models are built from logged runs by scripts/eval/blend.py; their complexity:
COMPOSITE_COMPLEXITY = {"blend_nn_C_memory+lgbm_contact": 4}


# ---------- goal tables ----------

def goal_table(goal: str, split: str | None = None, canary: bool = False) -> pd.DataFrame:
    """The rows a goal is scored on, with folds of `split`. canary=True appends the 8 canary
    matches as fold -1 (only for the canary check)."""
    from rallychain.tasks import canary_strokes, dev_strokes
    d = dev_strokes(split)
    if canary:
        d = pd.concat([d, canary_strokes()], ignore_index=True)
    if goal == "g1":
        return d
    if goal == "g1b":
        from rallychain.sim.end_model import end_table
        return end_table(d)
    if goal == "g2":
        from rallychain.value import load_value_table
        return load_value_table(d)
    raise NotImplementedError(f"{goal}: no model in the harness yet (scorer + interface only)")

_FE3 = ("frame", "rally", "memory")
Model("lgbm_fe3_lags5", "g1", _lgbm_fe(_FE3, n_lags=5), complexity=1.4,
      note="lgbm_fe_frame+rally+memory with 5 lags")
Model("lgbm_fe3_leaves31", "g1", _lgbm_fe(_FE3, params=dict(num_leaves=31, min_data_in_leaf=60)), complexity=1.4,
      note="lgbm_fe_frame+rally+memory, num_leaves 31, min_data_in_leaf 60")
Model("lgbm_fe3_ff5", "g1", _lgbm_fe(_FE3, params=dict(feature_fraction=0.5)), complexity=1.3,
      note="lgbm_fe_frame+rally+memory, feature_fraction 0.5")


# ---------- G2 hillclimb (Dec 20): engineered blocks, rallychain/value_fe.py ----------
_VFE_CACHE: dict = {}
VP_FE = dict(n_estimators=400, learning_rate=0.01, num_leaves=7, min_child_samples=500,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)


def _value_fe(blocks, params=None):
    def fn(d, test_fold, seed, threads):
        import lightgbm as lgb
        from rallychain.value_fe import build_value_fe
        key = (id(d), len(d), tuple(blocks))
        if key not in _VFE_CACHE:
            _VFE_CACHE.clear()
            _VFE_CACHE[key] = build_value_fe(d, blocks)
        X = _VFE_CACHE[key]
        tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
        prm = dict(VP_FE, **(params or {}))
        M = lgb.LGBMClassifier(**prm, random_state=seed, n_jobs=threads).fit(X[tr], d.win.to_numpy()[tr])
        return {"idx": d.index.to_numpy()[te], "y": d.win.to_numpy()[te], "p": M.predict_proba(X[te])[:, 1],
                "to_end": d.to_end.to_numpy()[te]}
    return fn


def value_fe_model(blocks, params=None, tag=""):
    name = "value_fe_" + "+".join(blocks) + tag
    if name not in REGISTRY:
        Model(name, "g2", _value_fe(blocks, params), complexity=1 + 0.1 * len(blocks) + (0.05 if params else 0),
              note=f"value LightGBM + blocks {blocks} {params or ''} (rallychain/value_fe.py)")
    return name


for _b in [("frame",), ("rally",), ("tempo",), ("vmem",), ("serve",)]:
    value_fe_model(_b)


def _value_hazard(blocks, mode="split", params=None):
    """V = h*w + (1-h)*c with h = P(rally ends on this stroke), w = P(hitter wins | ends now),
    c = P(hitter wins | rally goes on). mode 'split' = three binary models; 'multi' = one 4-class
    model over (ends now?, hitter wins?)."""
    def fn(d, test_fold, seed, threads):
        import lightgbm as lgb
        from rallychain.value_fe import build_value_fe
        key = (id(d), len(d), tuple(blocks))
        if key not in _VFE_CACHE:
            _VFE_CACHE.clear()
            _VFE_CACHE[key] = build_value_fe(d, blocks)
        X = _VFE_CACHE[key]
        tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
        win, last = d.win.to_numpy(), d.is_last.to_numpy()
        prm = dict(VP_FE, **(params or {}))
        mk = lambda: lgb.LGBMClassifier(**prm, random_state=seed, n_jobs=threads)
        if mode == "multi":
            yk = 2 * last.astype(int) + win
            P = mk().fit(X[tr], yk[tr]).predict_proba(X[te])
            p = P[:, 1] + P[:, 3]
        else:
            h = mk().fit(X[tr], last[tr]).predict_proba(X[te])[:, 1]
            w = mk().fit(X[tr & last], win[tr & last]).predict_proba(X[te])[:, 1]
            c = mk().fit(X[tr & ~last], win[tr & ~last]).predict_proba(X[te])[:, 1]
            p = h * w + (1 - h) * c
        return {"idx": d.index.to_numpy()[te], "y": win[te], "p": p, "to_end": d.to_end.to_numpy()[te]}
    return fn


def value_hazard_model(blocks=(), mode="split", params=None, tag=""):
    name = f"value_hz{mode}_" + ("+".join(blocks) or "base") + tag
    if name not in REGISTRY:
        Model(name, "g2", _value_hazard(blocks, mode, params), complexity=1.5 + 0.1 * len(blocks),
              note=f"hazard-decomposed V ({mode}) + blocks {blocks} {params or ''}")
    return name


for _m in ("split", "multi"):
    for _b in [(), ("frame", "rally", "tempo")]:
        value_hazard_model(_b, _m)


def _value_str(blocks, C=0.05, mode="plain"):
    """value_fe + cross-fitted Bradley-Terry strength gap (hitter minus opponent)."""
    def fn(d, test_fold, seed, threads):
        import warnings
        import lightgbm as lgb
        from rallychain.value_fe import build_value_fe, strength_feature
        warnings.filterwarnings("ignore", category=FutureWarning)
        key = (id(d), len(d), tuple(blocks))
        if key not in _VFE_CACHE:
            _VFE_CACHE.clear()
            _VFE_CACHE[key] = build_value_fe(d, blocks)
        X = _VFE_CACHE[key].copy()
        tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
        X["bt_gap"] = strength_feature(d, tr, te, C, seed=seed)
        win, last = d.win.to_numpy(), d.is_last.to_numpy()
        mk = lambda: lgb.LGBMClassifier(**VP_FE, random_state=seed, n_jobs=threads)
        if mode == "multi":
            P = mk().fit(X[tr], (2 * last.astype(int) + win)[tr]).predict_proba(X[te])
            p = P[:, 1] + P[:, 3]
        else:
            p = mk().fit(X[tr], win[tr]).predict_proba(X[te])[:, 1]
        return {"idx": d.index.to_numpy()[te], "y": win[te], "p": p, "to_end": d.to_end.to_numpy()[te]}
    return fn


for _b, _m in [((), "plain"), (("frame", "rally", "tempo"), "multi")]:
    for _C in (0.01, 0.05):
        _n = f"value_bt{_C}_{_m}_" + ("+".join(_b) or "base")
        Model(_n, "g2", _value_str(_b, _C, _m), complexity=1.6 + 0.1 * len(_b), note=f"BT strength C={_C} {_m} {_b}")


def _value_ens(blocks=("frame", "rally", "tempo", "stretch"), n_bag=3, use_lr=False, lr_C=0.01,
              lr_blocks=None, lr_weight=None):
    """Average of (a) the 4-class (ends now?, wins?) model bagged over n_bag sub-seeds and
    (b) the hazard split h*w + (1-h)*c with more capacity for h and w; optionally (c) a logistic
    regression on the same features (median-imputed, standardised)."""
    def fn(d, test_fold, seed, threads):
        import lightgbm as lgb
        from rallychain.value_fe import build_value_fe
        key = (id(d), len(d), tuple(blocks))
        if key not in _VFE_CACHE:
            _VFE_CACHE.clear()
            _VFE_CACHE[key] = build_value_fe(d, blocks)
        X = _VFE_CACHE[key]
        tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
        win, last = d.win.to_numpy(), d.is_last.to_numpy()
        yk = 2 * last.astype(int) + win
        B = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=threads)
        R = dict(n_estimators=400, learning_rate=0.01, num_leaves=7, min_child_samples=500)
        M = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=200)
        ps = []
        for b in range(n_bag):
            Q = lgb.LGBMClassifier(**B, **R, random_state=seed * 100 + b).fit(X[tr], yk[tr]).predict_proba(X[te])
            ps.append(Q[:, 1] + Q[:, 3])
        p4 = np.mean(ps, 0)
        h = lgb.LGBMClassifier(**B, **M, random_state=seed).fit(X[tr], last[tr]).predict_proba(X[te])[:, 1]
        w = lgb.LGBMClassifier(**B, **M, random_state=seed).fit(X[tr & last], win[tr & last]).predict_proba(X[te])[:, 1]
        c = lgb.LGBMClassifier(**B, **R, random_state=seed).fit(X[tr & ~last], win[tr & ~last]).predict_proba(X[te])[:, 1]
        parts = [p4, h * w + (1 - h) * c]
        if use_lr:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            Xn = X.copy() if lr_blocks is None else build_value_fe(d, lr_blocks)
            for col in Xn.columns:
                if str(Xn[col].dtype) == "category":
                    Xn[col] = Xn[col].cat.codes.astype(float)
            Xn = pd.get_dummies(Xn, columns=[c_ for c_ in ("prev1", "prev2", "prev3") if c_ in Xn], dtype=float)
            lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               LogisticRegression(C=lr_C, max_iter=3000))
            parts.append(lr.fit(Xn[tr], win[tr]).predict_proba(Xn[te])[:, 1])
        p = np.mean(parts, 0)
        if use_lr and lr_weight is not None:
            p = (1 - lr_weight) * np.mean(parts[:2], 0) + lr_weight * parts[2]
        return {"idx": d.index.to_numpy()[te], "y": win[te], "p": p, "to_end": d.to_end.to_numpy()[te]}
    return fn


Model("value_ens", "g2", _value_ens(), complexity=2.5,
      note="mean of bagged 4-class V and hazard-split V; blocks frame+rally+tempo+stretch")
Model("value_ens_lr", "g2", _value_ens(use_lr=True), complexity=2.7,
      note="value_ens + logistic regression member")
Model("value_ens_lr001", "g2", _value_ens(use_lr=True, lr_C=0.001), complexity=2.7,
      note="value_ens + logistic regression member (C=0.001), equal-weight mean of 3 members")
Model("value_ens_lrvmem", "g2", _value_ens(use_lr=True, lr_C=0.001, lr_weight=0.5,
                                           lr_blocks=("frame", "rally", "tempo", "stretch", "vmem")),
      complexity=2.8, note="trees (4-class + hazard) averaged, then 50/50 with a logistic regression that also sees match memory of outcomes (vmem)")
Model("value_ens_lrvlite", "g2", _value_ens(use_lr=True, lr_C=0.001,
                                            lr_blocks=("frame", "rally", "tempo", "stretch", "vmemlite")),
      complexity=2.75, note="value_ens_lr001 with the logistic member also seeing one match-memory feature: hitter's point share so far, shrunk to .5 with 20 pseudo-rallies")
Model("value_ens_lrvmem3", "g2", _value_ens(use_lr=True, lr_C=0.001,
                                           lr_blocks=("frame", "rally", "tempo", "stretch", "vmem")),
      complexity=2.8, note="value_ens_lr001 with full vmem in the logistic member, equal 1/3 weights")
Model("lgbm_fe4_mem2", "g1", _lgbm_fe(_FE3 + ("memory2",)), complexity=1.4,
      note="lgbm_fe_frame+rally+memory + memory2 (reply mix by exact prev type, recent-8 mix, opponent mix)")
Model("lgbm_fe5", "g1", _lgbm_fe(_FE3 + ("memory2", "tempo")), complexity=1.5,
      note="lgbm_fe_frame+rally+memory + memory2 + tempo (tempo allowed by mel Dec 20)")
Model("nn_C_memory_x", "g1", _nn("C_memory_x"), complexity=3.3,
      note="C memory transformer + rally counts, match-memory mix, tempo as per-stroke inputs")
Model("nn_A_x", "g1", _nn("A_x"), complexity=2.3,
      note="A transformer (no memory module) + rally counts, match-memory mix, tempo inputs")
_FE5 = _FE3 + ("memory2", "tempo")
Model("lgbm_fe5_pl200", "g1", _lgbm_fe(_FE5, player=200), complexity=1.6,
      note="lgbm_fe5 + shrunk player effect (type mix over other training matches, tau 200)")
Model("lgbm_fe5_pl50", "g1", _lgbm_fe(_FE5, player=50), complexity=1.6,
      note="lgbm_fe5 + shrunk player effect, tau 50")
Model("nn_C_memory_xs", "g1", _nn("C_memory_xs"), complexity=3.4,
      note="C memory transformer + rally/memory/memory2/tempo inputs in ctx AND a skip MLP straight to the output state")


# ---------- G1b rally end / outcome (Dec 20, rallychain/sim/end_model.py) ----------

def _end_freq(d, test_fold, seed, threads):
    """P(outcome | shot type, serve or not), add-1 smoothed: the no-state baseline."""
    from rallychain.sim.end_model import N_OUT
    t = d[d.is_end_target]
    key = t.y.to_numpy() * 2 + (t.ball_round == 1).to_numpy()
    tr, te = (t.fold != test_fold).to_numpy(), (t.fold == test_fold).to_numpy()
    C = np.ones((40, N_OUT)); np.add.at(C, (key[tr], t.o.to_numpy()[tr]), 1)
    P = (C / C.sum(1, keepdims=True))[key[te]]
    return {"idx": t.index.to_numpy()[te], "y": t.o.to_numpy()[te], "P": P}


END_PARAMS = dict(objective="multiclass", num_class=4, learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=5.0, cat_smooth=50, cat_l2=20, min_data_per_group=200, max_cat_threshold=16,
                  verbose=-1)


def end_design(d, blocks, extra=None):
    """fe features of each stroke's contact state + the shot played (categorical)."""
    from rallychain.lgbm_fe import build_fe
    from rallychain.sim.end_model import shot_now
    key = ("end", id(d), len(d), tuple(blocks), extra)
    if key not in _FE_CACHE:
        _FE_CACHE.clear()
        X = build_fe(d, blocks, "contact", 3)
        X["shot_now"] = shot_now(d.y)
        if extra:
            from rallychain.sim import end_feats
            X = pd.concat([X, end_feats.build(d, extra)], axis=1)
        _FE_CACHE[key] = X
    return _FE_CACHE[key]


def _end_lgbm(blocks, params=None, drop_ids=False, extra=None):
    def fn(d, test_fold, seed, threads):
        import lightgbm as lgb
        prm = dict(END_PARAMS, **(params or {}), seed=seed, num_threads=threads)
        X = end_design(d, blocks, extra)
        t = d[d.is_end_target]
        X = X.loc[t.index]
        if drop_ids:
            X = X.drop(columns=["hitter", "opponent"])
        y, fold, matches = t.o.to_numpy(), t.fold.to_numpy(), t.match.to_numpy()
        tr, te = fold != test_fold, fold == test_fold
        es = np.isin(matches, list(_inner_es(matches[tr], test_fold))) & tr
        fit = tr & ~es
        b = lgb.train(prm, lgb.Dataset(X[fit], y[fit]), 4000, valid_sets=[lgb.Dataset(X[es], y[es])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        return {"idx": t.index.to_numpy()[te], "y": y[te], "P": b.predict(X[te], num_iteration=b.best_iteration)}
    return fn


def end_model(blocks=(), params=None, drop_ids=False, extra=None, tag=""):
    name = "end_lgbm_" + ("+".join(blocks) or "contact") + ("_noid" if drop_ids else "") + \
        (("+" + extra) if extra else "") + tag
    if name not in REGISTRY:
        Model(name, "g1b", _end_lgbm(blocks, params, drop_ids, extra),
              complexity=1 + 0.1 * len(blocks) + (0.1 if extra else 0) + (0.05 if params else 0),
              note=f"rally-end LightGBM: contact fields + blocks {blocks} + shot played; extra {extra}; {params or ''}")
    return name


Model("end_freq", "g1b", _end_freq, complexity=0.5, note="P(outcome | shot type, serve?) frequencies")
end_model(())
end_model(_FE5)
end_model(_FE5, drop_ids=True)
end_model(_FE5, extra="omem")
end_model(_FE5, extra="geo")
end_model(_FE5, extra="omem.geo")
end_model(_FE5, params=dict(num_leaves=7, min_data_in_leaf=200), tag="_small")
end_model(_FE5, params=dict(num_leaves=31, min_data_in_leaf=60), tag="_big")
Model("nn_C_memory_xs_loop", "g1", _nn("C_memory_xs_loop"), complexity=3.2,
      note="nn_C_memory_xs with one shared transformer layer looped 3 times (literature review)")
Model("lgbm_fe5_lr015", "g1", _lgbm_fe(_FE5, params=dict(learning_rate=0.015)), complexity=1.5,
      note="lgbm_fe5, learning rate 0.015")
Model("lgbm_fe5_leaves7", "g1", _lgbm_fe(_FE5, params=dict(num_leaves=7, min_data_in_leaf=150)), complexity=1.5,
      note="lgbm_fe5, num_leaves 7, min_data_in_leaf 150")
Model("lgbm_fe5_ff6", "g1", _lgbm_fe(_FE5, params=dict(feature_fraction=0.6, lambda_l2=10.0)), complexity=1.5,
      note="lgbm_fe5, feature_fraction 0.6, lambda_l2 10")
Model("lgbm_fe5_lags2", "g1", _lgbm_fe(_FE5, n_lags=2), complexity=1.45,
      note="lgbm_fe5 with 2 lags (literature: history saturates)")
Model("lgbm_fe5_ff5", "g1", _lgbm_fe(_FE5, params=dict(feature_fraction=0.5)), complexity=1.5,
      note="lgbm_fe5, feature_fraction 0.5")
Model("lgbm_fe5_tuned", "g1", _lgbm_fe(_FE5, params=dict(learning_rate=0.015, feature_fraction=0.6, lambda_l2=10.0), n_lags=2),
      complexity=1.45, note="lgbm_fe5 with 2 lags, learning rate 0.015, feature_fraction 0.6, lambda_l2 10")
Model("nn_C_memory_xs_dir", "g1", _nn("C_memory_xs_dir"), complexity=3.5,
      note="nn_C_memory_xs_land3 + call-direction head (3 logits per type) + from-lane / contact-point inputs")
Model("nn_C_memory_xs_land3", "g1", _nn("C_memory_xs_land3"), complexity=3.4,
      note="nn_C_memory_xs with landing loss weight 3 (was 1), for the landing gate")


# ---------- G1 shot models beyond LightGBM (Dec 22: mel, "whatever works best") ----------

def _fe_table(d, n_lags=2):
    from rallychain.lgbm_fe import build_fe
    key = (id(d), len(d), _FE5, n_lags)
    if key not in _FE_CACHE:
        _FE_CACHE.clear()
        _FE_CACHE[key] = build_fe(d, _FE5, "contact", n_lags)
    return _FE_CACHE[key]


def _split(d, test_fold):
    tgt = d[d.is_target]
    y, fold, matches = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
    tr, te = fold != test_fold, fold == test_fold
    es = np.isin(matches, list(_inner_es(matches[tr], test_fold))) & tr
    return tgt, y, tr & ~es, es, te


def _cat_fe(params=None):
    """CatBoost on the lgbm_fe5_tuned feature table (ordered boosting, native categoricals)."""
    def fn(d, test_fold, seed, threads):
        from catboost import CatBoostClassifier, Pool
        from rallychain.data import N_TYPES
        tgt, y, fit, es, te = _split(d, test_fold)
        X = _fe_table(d).loc[tgt.index].copy()
        cats = [c for c in X.columns if str(X[c].dtype) == "category"]
        for c in cats:
            X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        prm = dict(loss_function="MultiClass", iterations=4000, learning_rate=0.06, depth=6, l2_leaf_reg=5,
                   random_seed=seed, thread_count=threads, od_type="Iter", od_wait=100, verbose=False, allow_writing_files=False,
                   **(params or {}))
        m = CatBoostClassifier(**prm)
        m.fit(Pool(X[fit], y[fit], cat_features=cats), eval_set=Pool(X[es], y[es], cat_features=cats), use_best_model=True)
        Pc = m.predict_proba(Pool(X[te], cat_features=cats))
        P = np.zeros((len(Pc), N_TYPES)); P[:, np.asarray(m.classes_, int)] = Pc  # serves never are targets
        return {"idx": tgt.index.to_numpy()[te], "y": y[te], "P": P}
    return fn


def _mlp_fe(hidden=512, layers=3, drop=0.3, lr=1e-3, wd=1e-4, n_ens=1):
    """MLP on the same feature table: numeric standardised (NaN -> 0 + missing flag), categoricals one-hot."""
    def fn(d, test_fold, seed, threads):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from rallychain.data import N_TYPES
        torch.set_num_threads(threads)
        tgt, y, fit, es, te = _split(d, test_fold)
        X = _fe_table(d).loc[tgt.index]
        cats = [c for c in X.columns if str(X[c].dtype) == "category"]
        num = X.drop(columns=cats).to_numpy(float)
        miss = np.isnan(num); keep = miss.any(0)
        mu = np.nanmean(num[fit], 0); sd = np.nanstd(num[fit], 0) + 1e-6
        Z = np.nan_to_num((num - mu) / sd).clip(-6, 6)
        oh = pd.get_dummies(X[cats].astype(str)).to_numpy(float)
        A = torch.tensor(np.concatenate([Z, miss[:, keep], oh], 1), dtype=torch.float32)
        Y = torch.tensor(y)
        Ps = [_mlp_train(A, Y, fit, es, te, seed if j == 0 else seed * 100 + j, hidden, layers, drop, lr, wd, N_TYPES) for j in range(n_ens)]
        return {"idx": tgt.index.to_numpy()[te], "y": y[te], "P": np.mean(Ps, 0)}
    return fn


def _mlp_train(A, Y, fit, es, te, seed, hidden, layers, drop, lr, wd, n_out, return_net=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mods, w = [], A.shape[1]
    for _ in range(layers):
        mods += [nn.Linear(w, hidden), nn.GELU(), nn.Dropout(drop)]; w = hidden
    net = nn.Sequential(*mods, nn.Linear(w, n_out))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    fi, ei = np.where(fit)[0], np.where(es)[0]
    best, best_state, bad = 1e9, None, 0
    for ep in range(200):
        net.train(); rng.shuffle(fi)
        for s in range(0, len(fi), 256):
            b = fi[s:s + 256]
            loss = F.cross_entropy(net(A[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = F.cross_entropy(net(A[ei]), Y[ei]).item()
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state); net.eval()
    if return_net is not None:
        return_net(net)
    with torch.no_grad():
        return F.softmax(net(A[np.where(te)[0]]), -1).numpy()


Model("cat_fe5", "g1", _cat_fe(), complexity=1.5, note="CatBoost on the lgbm_fe5_tuned features")
Model("mlp_fe5", "g1", _mlp_fe(), complexity=1.6, note="3x512 MLP on the lgbm_fe5_tuned features (standardised, missing flags, one-hot)")
Model("mlp_fe5_w1024", "g1", _mlp_fe(hidden=1024, drop=0.4, lr=5e-4), complexity=1.7, note="mlp_fe5, 3x1024, dropout 0.4, lr 5e-4")
Model("mlp_fe5_l2", "g1", _mlp_fe(hidden=512, layers=2, drop=0.3, lr=5e-4, wd=1e-3), complexity=1.6, note="mlp_fe5, 2x512, lr 5e-4, wd 1e-3")
Model("mlp_fe5_l2_e5", "g1", _mlp_fe(hidden=512, layers=2, drop=0.3, lr=5e-4, wd=1e-3, n_ens=5), complexity=1.8,
      note="mlp_fe5_l2, average of 5 nets (seeds)")
