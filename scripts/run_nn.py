"""Train and score the neural next-shot models with the same 5-fold CV by match as the baselines.

Usage: python scripts/run_nn.py <config> [<config> ...] [--seeds 3] [--threads 2]
Configs are listed in CONFIGS below. The 14 locked test matches never enter (dev_strokes filters
them out at load time). Early stopping uses the same inner split as LightGBM: ~10% of each fold's
training matches.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.metrics import evaluate  # noqa: E402
from rallychain.nn.models import LatentNet, NextShotNet, StrokeAE  # noqa: E402
from rallychain.nn.seq import SX, SY, build_rallies, collate  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402

CACHE = f"/tmp/rallychain_rallies_{os.environ.get('RALLYCHAIN_SPLIT', 'A').upper()}.pkl"  # folds are baked in
BASE = dict(arch="A", drop=0.3, p_mask=0.2)  # chosen on folds 0-1 (see logs/tune*.log)
CONFIGS = {
    # first pass (dropout 0.1)
    "A": dict(arch="A"),
    "B": dict(arch="B"),
    "B2_vq": dict(arch="B", vq=128),
    # tuning sweep (folds 0-1 only)
    "A_noland": dict(arch="A", w_land=0.0),
    "A_drop3": dict(BASE),
    "A_d64": dict(arch="A", d=64, layers=2),
    "A_ls": dict(arch="A", ls=0.1),
    "A_lr3e4": dict(arch="A", lr=3e-4, wd=0.05),
    "A_cos": dict(arch="A", cosine=True, epochs=25, patience=25, lr=2e-3),
    "A_cos_drop": dict(arch="A", cosine=True, epochs=25, patience=25, lr=2e-3, drop=0.2, p_mask=0.15),
    "A_cos_players": dict(arch="A", cosine=True, epochs=25, patience=25, lr=2e-3, players=True),
    # ablations on the tuned A
    "A_gru": dict(arch="A", kind="gru"),  # first pass, dropout 0.1
    "A_gru3": dict(BASE, kind="gru"),
    "A_win1": dict(BASE, window=1),
    "A_win2": dict(BASE, window=2),
    "A_win4": dict(BASE, window=4),
    "A_nocontact": dict(BASE, contact=False),
    "A_nopressure": dict(BASE, pressure=False),
    # C modules on the tuned A, one at a time, then together
    "C_players": dict(BASE, players=True),
    "C_memory": dict(BASE, memory=True),
    # Dec 20 hillclimb: C_memory + engineered per-stroke inputs (rallychain/lgbm_fe.py blocks) in ctx
    "C_memory_x": dict(BASE, memory=True, extra=("rally", "memory", "tempo")),
    "A_x": dict(BASE, extra=("rally", "memory", "tempo")),
    "C_memory_xs_loop": dict(BASE, memory=True, extra=("rally", "memory", "memory2", "tempo"), extra_skip=True,
                             layers=1, loops=3),
    "C_memory_xs_land3": dict(BASE, memory=True, extra=("rally", "memory", "memory2", "tempo"), extra_skip=True, w_land=3.0),
    "C_memory_xs_dir": dict(BASE, memory=True, extra=("rally", "memory", "memory2", "tempo", "fromlane"), extra_skip=True,
                            w_land=3.0, w_dir=1.0),
    "C_memory_xs": dict(BASE, memory=True, extra=("rally", "memory", "memory2", "tempo"), extra_skip=True),
    "C_players_memory": dict(BASE, players=True, memory=True),
    "C_gru_players": dict(BASE, kind="gru", players=True),
    "C_gru_memory": dict(BASE, kind="gru", memory=True),
    "C_gru_players_memory": dict(BASE, kind="gru", players=True, memory=True),
    # B with the same modules
    "B_skip": dict(arch="B", skip=True),
    "B_nopre": dict(arch="B", pretrain=0),
    "B_players_memory": dict(arch="B", players=True, memory=True),
}


def load_rallies():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    d = dev_strokes()
    rs = build_rallies(d)
    with open(CACHE, "wb") as f:
        pickle.dump(rs, f)
    return rs


def extras(rs, b, match_ids):
    """Fields for the match-memory module."""
    b["match_id"] = torch.tensor([match_ids[r.match][0] for r in rs])
    b["rally_idx"] = torch.tensor([r.rally_idx for r in rs])
    T = b["pad"].shape[1]
    hs = torch.zeros(len(rs), T, dtype=torch.long)
    for i, r in enumerate(rs):
        p0 = match_ids[r.match][1]
        hs[i, :len(r.y)] = torch.from_numpy((r.hitter == p0).astype(int))
    b["hitter_side"] = hs
    b["winner_side"] = torch.tensor([-1 if r.winner is None else int(r.winner == match_ids[r.match][1])
                                     for r in rs])
    return b


def batches(rs, bs, rng, by_match, match_ids, pids, shuffle=True):
    if by_match:  # whole matches together, so earlier rallies are in the batch for the memory
        ms = sorted({r.match for r in rs})
        if shuffle:
            rng.shuffle(ms)
        groups = [ms[i:i + 2] for i in range(0, len(ms), 2)]
        for g in groups:
            sub = [r for r in rs if r.match in g]
            yield sub, extras(sub, collate(sub, pids), match_ids)
    else:
        L = np.array([len(r.y) for r in rs])
        if shuffle:  # length-bucketed: shuffle, sort within chunks of 50 batches, shuffle batches
            idx = rng.permutation(len(rs))
            chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]
            idx = np.concatenate([c[np.argsort(L[c], kind="stable")] for c in chunks])
            bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
            rng.shuffle(bl)
        else:
            idx = np.argsort(L, kind="stable")
            bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        for bi in bl:
            sub = [rs[j] for j in bi]
            yield sub, extras(sub, collate(sub, pids), match_ids)


def build_model(cfg, n_players, fit_rs, match_ids, pids, seed):
    if cfg["arch"] == "A":
        return NextShotNet(d=cfg.get("d", 96), layers=cfg.get("layers", 3), kind=cfg.get("kind", "transformer"),
                           n_players=n_players if cfg.get("players") else 0, memory=cfg.get("memory", False),
                           window=cfg.get("window"), contact=cfg.get("contact", True),
                           pressure=cfg.get("pressure", True), drop=cfg.get("drop", 0.1),
                           p_mask=cfg.get("p_mask", 0.1), w_land=cfg.get("w_land", 1.0), ls=cfg.get("ls", 0.0),
                           n_ctx=cfg.get("n_ctx", 9), extra_skip=cfg.get("extra_skip", False), loops=cfg.get("loops", 1),
                           w_dir=cfg.get("w_dir", 0.0))
    ae = StrokeAE(d=96, zdim=32, vq=cfg.get("vq", 0))
    ep = cfg.get("pretrain", 15)
    if ep:  # stage 1: masked stroke autoencoder on the fold's training strokes only
        opt = torch.optim.AdamW(ae.parameters(), 2e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        for e in range(ep):
            ae.train()
            for sub, b in batches(fit_rs, 64, rng, False, match_ids, pids):
                v = ~b["pad"]
                z, _, vql = ae.encode(b["self_cat"][v], b["self_num"][v], b["self_known"][v])
                loss = ae.recon_loss(z, b["self_cat"][v], b["self_num"][v], b["self_known"][v]) + vql
                opt.zero_grad(); loss.backward(); opt.step()
    return LatentNet(ae, skip=cfg.get("skip", False), n_players=n_players if cfg.get("players") else 0,
                     memory=cfg.get("memory", False))


def gather(model, rs, match_ids, pids, by_match):
    """Predictions for every target stroke in rs: P (N,18), landing summary, row idx."""
    model.eval()
    out = {k: [] for k in ["P", "y", "idx", "land_true", "land_mean", "land_mode_true", "land_nll", "land_mix", "P_dir"]}
    with torch.no_grad():
        for sub, b in batches(rs, 128, None, by_match, match_ids, pids, shuffle=False):
            P, h = model.predict(b)
            m = b["y"] >= 0
            Pm, hm = P[m], h[m]
            idx = np.concatenate([r.idx[np.where(r.is_target)[0]] for r in sub])
            # rows come out in (rally, position) order, same as the mask
            out["P"].append(Pm.numpy()); out["y"].append(b["y"][m].numpy()); out["idx"].append(idx)
            # landing: expected position under the full prediction, and the true-type mixture
            n = hm.shape[0]
            allt = torch.arange(N_TYPES).expand(n, N_TYPES)
            logw, mu, sig = model.head.mixture(hm.unsqueeze(1).expand(-1, N_TYPES, -1), allt)
            mean_t = (logw.exp().unsqueeze(-1) * mu).sum(-2)  # (n, 18, 2)
            out["land_mean"].append((Pm.unsqueeze(-1) * mean_t).sum(1).numpy())
            # full per-type landing mixture (n, 18, k, 5) = [log w, mu_u, mu_v, sig_u, sig_v] in normalised coords
            out["land_mix"].append(torch.cat([logw.unsqueeze(-1), mu, sig], -1).numpy().astype(np.float32))
            yt = b["y"][m]
            out["land_mode_true"].append(mean_t[torch.arange(n), yt].numpy())
            lt = b["land"][m]; lk = b["land_known"][m]
            nll = torch.full((n,), float("nan"))
            if lk.any():
                nll[lk] = model.head.land_nll(hm[lk], yt[lk], lt[lk])
            out["land_nll"].append(nll.numpy())
            out["land_true"].append(np.where(lk.unsqueeze(-1).numpy(), lt.numpy(), np.nan))
            if getattr(model, "dir_head", None) is not None:
                out["P_dir"].append(model.dir_probs(hm).numpy().astype(np.float32))
    return {k: np.concatenate(v) for k, v in out.items() if v}


def land_err(a, b):
    """Euclidean distance in court units -> cm (1 unit ~ 2 cm)."""
    dx = (a[:, 0] - b[:, 0]) * SX; dy = (a[:, 1] - b[:, 1]) * SY
    return np.sqrt(dx ** 2 + dy ** 2) * 2


def run_fold(cfg, rs, f, seed, match_ids):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = [r for r in rs if r.fold != f]
    te = [r for r in rs if r.fold == f]
    tm = np.unique([r.match for r in tr]); rng = np.random.default_rng(f)
    es_m = set(rng.choice(tm, max(1, len(tm) // 10), replace=False))  # same as run_lgbm.py
    fit = [r for r in tr if r.match not in es_m]
    es = [r for r in tr if r.match in es_m]
    players = sorted({p for r in fit for p in np.concatenate([r.hitter, r.opponent])})
    pids = {p: i + 1 for i, p in enumerate(players)}
    by_match = cfg.get("memory", False)
    model = build_model(cfg, len(players), fit, match_ids, pids, seed)
    opt = torch.optim.AdamW(model.parameters(), cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 0.01))
    best, best_state, bad, rng = 1e9, None, 0, np.random.default_rng(seed)
    n_ep = cfg.get("epochs", 60)
    sched = None
    if cfg.get("cosine"):  # linear warmup (1 epoch) then cosine decay to 0 over n_ep epochs
        n_b = sum(1 for _ in batches(fit, 32, np.random.default_rng(0), by_match, match_ids, pids))
        tot = n_ep * n_b
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / n_b) * 0.5 * (1 + np.cos(np.pi * min(s, tot) / tot)))
    for ep in range(n_ep):
        model.train()
        for sub, b in batches(fit, cfg.get("bs", 32), rng, by_match, match_ids, pids):
            loss, ce, ln = model.loss(b)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sched is not None:
                sched.step()
        g = gather(model, es, match_ids, pids, by_match)
        v = -np.log(np.clip(g["P"][np.arange(len(g["y"])), g["y"]], 1e-12, 1)).mean()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 6):
                break
    model.load_state_dict(best_state)
    return gather(model, te, match_ids, pids, by_match), ep + 1, best, model, pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rs = load_rallies()
    match_ids = {}
    for r in rs:
        if r.match not in match_ids:
            match_ids[r.match] = (len(match_ids), sorted(set(r.hitter) | set(r.opponent))[0])
    os.makedirs("results/oof", exist_ok=True)
    for name in a.configs:
        cfg = CONFIGS[name]; t0 = time.time()
        per_seed, eps = [], []
        for s in range(a.seeds):
            parts = []
            for f in range(a.folds):
                g, ep, _, model, _ = run_fold(cfg, rs, f, s, match_ids)
                g["fold"] = np.full(len(g["y"]), f); parts.append(g); eps.append(ep)
                print(f"{name} seed {s} fold {f}: top1 {(g['P'].argmax(1) == g['y']).mean():.3f} "
                      f"epochs {ep} ({time.time() - t0:.0f}s)", flush=True)
                if s == 0 and f == 0:
                    torch.save(model.state_dict(), f"results/oof/nn_{name}_fold0.pt")
            per_seed.append({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        G = per_seed[0]
        order = np.argsort(G["idx"]); G = {k: v[order] for k, v in G.items()}
        Ps = []
        for g in per_seed:
            o = np.argsort(g["idx"]); Ps.append(g["P"][o])
        P = np.mean(Ps, 0)  # seed ensemble
        y = G["y"]
        from rallychain.tasks import dev_strokes as _ds  # noqa: F401  (for groups)
        matches = np.array([r.match for r in rs for _ in np.where(r.is_target)[0]])
        idx_all = np.concatenate([r.idx[np.where(r.is_target)[0]] for r in rs])
        mmap = dict(zip(idx_all, matches))
        groups = np.array([mmap[i] for i in G["idx"]])
        res = evaluate(P, y, groups=groups)
        single = [evaluate(p, y)["top1"] for p in Ps]
        lk = ~np.isnan(G["land_true"][:, 0])
        res.update(
            model=f"nn_{name}", seeds=a.seeds, top1_single_seed_mean=float(np.mean(single)),
            per_fold_top1=[float((P[G["fold"] == f].argmax(1) == y[G["fold"] == f]).mean()) for f in range(a.folds)],
            land_nll=float(np.nanmean(G["land_nll"])),
            land_med_cm_pred=float(np.median(land_err(G["land_mean"][lk], G["land_true"][lk]))),
            land_med_cm_truetype=float(np.median(land_err(G["land_mode_true"][lk], G["land_true"][lk]))),
            n_params=int(sum(p.numel() for p in model.parameters())), epochs=eps,
            secs=round(time.time() - t0, 1), cfg=cfg)
        print(json.dumps(res), flush=True)
        if a.folds < 5:
            print(json.dumps({"model": name, "folds": a.folds, "top1": res["top1"], "nll": res["nll"],
                              "top3": res["top3"]}), flush=True)
            continue
        np.savez_compressed(f"results/oof/nn_{name}.npz", P=P, **{k: v for k, v in G.items() if k != "P"})
        with open("results/nn_metrics.jsonl", "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
