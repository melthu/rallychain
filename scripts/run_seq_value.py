"""Shared-encoder sequence model: one GRU over the whole rally so far, four heads read at the moment
of contact with stroke t:
    V(s)            P(hitter wins the rally)
    pi(a | s)       next-shot type (the 'at contact' next-shot task, 18 types)
    Q(s, a)         P(win | shot type)
    Q(s, a, land)   P(win | shot type + where it lands)
Each stroke becomes a token: contact point, both players' positions, hit height (known at contact)
+ shot-type embedding + landing / backhand / around-head (known once the shot is played).
The GRU only sees tokens of strokes 1..t-1; stroke t enters through its contact features.

    python scripts/run_seq_value.py      # 5 folds, ~10 min on 4 CPU cores
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.value import load_value_table  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "value")
torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

CONTACT = ["c_lat", "c_dep", "player_location_lat", "player_location_dep", "opponent_location_lat",
           "opponent_location_dep"]
EXEC = ["landing_lat", "landing_dep"]


def tensors(d: pd.DataFrame):
    """Pad rallies to [R, T, ...]."""
    d = d.copy()
    d["hh"] = (d.hit_height == 1).astype(float)
    d["lh"] = (d.landing_height == 1).astype(float)
    d["bh"] = d.backhand.fillna(0).astype(float)
    d["ah"] = d.aroundhead.fillna(0).astype(float)
    cont = d[CONTACT].to_numpy(float) / 100
    contact = np.c_[np.nan_to_num(cont), np.isnan(cont[:, [0, 2]]).astype(float), d.hh,
                    d.score_hitter / 21, d.score_opponent / 21, d.score_diff / 10, d["set"] / 3,
                    np.minimum(d.ball_round, 30) / 20]
    ex = d[EXEC].to_numpy(float) / 100
    exe = np.c_[np.nan_to_num(ex), np.isnan(ex[:, :1]).astype(float), d.lh, d.bh, d.ah]
    rid = d.rally_id.values
    starts = np.r_[0, np.where(rid[1:] != rid[:-1])[0] + 1, len(d)]
    R, T = len(starts) - 1, int(np.diff(starts).max())
    C = np.zeros((R, T, contact.shape[1]), np.float32)
    E = np.zeros((R, T, exe.shape[1]), np.float32)
    A = np.zeros((R, T), np.int64)
    Y = np.zeros((R, T), np.float32)
    M = np.zeros((R, T), bool)
    row = np.full((R, T), -1)
    for r in range(R):
        a, b = starts[r], starts[r + 1]
        n = b - a
        C[r, :n], E[r, :n], A[r, :n], Y[r, :n], M[r, :n] = contact[a:b], exe[a:b], d.y.values[a:b], d.win.values[a:b], True
        row[r, :n] = np.arange(a, b)
    match = d.match.values[starts[:-1]]
    fold = d.fold.values[starts[:-1]]
    return dict(C=torch.tensor(C), E=torch.tensor(E), A=torch.tensor(A), Y=torch.tensor(Y),
                M=torch.tensor(M), row=row, match=match, fold=fold)


class SeqValue(nn.Module):
    def __init__(self, nc, ne, h=96, emb=16, p=0.2):
        super().__init__()
        self.emb = nn.Embedding(N_TYPES + 1, emb)
        self.tok = nn.Sequential(nn.Linear(nc + ne + emb, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))
        self.gru = nn.GRU(h, h, batch_first=True)
        self.h0 = nn.Parameter(torch.zeros(h))
        self.state = nn.Sequential(nn.Linear(h + nc, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU())
        self.v = nn.Linear(h, 1)
        self.pi = nn.Linear(h, N_TYPES)
        self.q = nn.Sequential(nn.Linear(h + emb, h), nn.GELU(), nn.Linear(h, 1))
        self.qx = nn.Sequential(nn.Linear(h + emb + ne, h), nn.GELU(), nn.Linear(h, 1))

    def encode(self, C, E, A):
        x = self.tok(torch.cat([C, E, self.emb(A)], -1))
        H, _ = self.gru(x)
        prev = torch.cat([self.h0.expand(H.shape[0], 1, -1), H[:, :-1]], 1)  # strokes 1..t-1 only
        return self.state(torch.cat([prev, C], -1))

    def forward(self, C, E, A):
        z = self.encode(C, E, A)
        ea = self.emb(A)
        return (self.v(z).squeeze(-1), self.pi(z), self.q(torch.cat([z, ea], -1)).squeeze(-1),
                self.qx(torch.cat([z, ea, E], -1)).squeeze(-1), z)

    def q_all(self, z):
        outs = []
        for a in range(N_TYPES):
            ea = self.emb(torch.full(z.shape[:-1], a, dtype=torch.long))
            outs.append(torch.sigmoid(self.q(torch.cat([z, ea], -1)).squeeze(-1)))
        return torch.stack(outs, -1)


def loss_fn(out, b):
    v, pi, q, qx, _ = out
    M, Y, A = b["M"], b["Y"], b["A"]
    bce = lambda lo: F.binary_cross_entropy_with_logits(lo[M], Y[M])  # noqa: E731
    known = M & (A < N_TYPES)
    ce = F.cross_entropy(pi[known], A[known])
    return bce(v) + bce(q) + bce(qx) + ce


def batch(T, idx):
    return {k: T[k][idx] for k in ["C", "E", "A", "Y", "M"]}


def train(T, tr_idx, epochs=40, bs=64, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ms = np.unique(T["match"][tr_idx])
    val_m = set(rng.choice(ms, max(2, len(ms) // 8), replace=False))
    va = np.array([i for i in tr_idx if T["match"][i] in val_m])
    tr = np.array([i for i in tr_idx if T["match"][i] not in val_m])
    model = SeqValue(T["C"].shape[-1], T["E"].shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        for k in range(0, len(tr), bs):
            b = batch(T, tr[k:k + bs])
            opt.zero_grad()
            loss_fn(model(b["C"], b["E"], b["A"]), b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            b = batch(T, va)
            vl = loss_fn(model(b["C"], b["E"], b["A"]), b).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    return model, ep + 1


def main():
    t0 = time.time()
    d = load_value_table()
    T = tensors(d)
    n = len(d)
    res = {k: np.zeros(n) for k in ["v", "q_type", "q_exec"]}
    res["pi"] = np.zeros((n, N_TYPES))
    res["q_type_cf"] = np.zeros((n, N_TYPES))
    for f in range(5):
        tr_idx = np.where(T["fold"] != f)[0]
        te_idx = np.where(T["fold"] == f)[0]
        model, ep = train(T, tr_idx)
        model.eval()
        with torch.no_grad():
            b = batch(T, te_idx)
            v, pi, q, qx, z = model(b["C"], b["E"], b["A"])
            qa = model.q_all(z)
            M = b["M"].numpy()
            rows = T["row"][te_idx][M]
            res["v"][rows] = torch.sigmoid(v).numpy()[M]
            res["q_type"][rows] = torch.sigmoid(q).numpy()[M]
            res["q_exec"][rows] = torch.sigmoid(qx).numpy()[M]
            res["pi"][rows] = torch.softmax(pi, -1).numpy()[M]
            res["q_type_cf"][rows] = qa.numpy()[M]
        print(f"fold {f}: {ep} epochs, {time.time()-t0:.0f}s", flush=True)

    y = d.win.values
    rows = []
    far = (d.to_end >= 2).values
    for k, name in [("v", "GRU V(state)"), ("q_type", "GRU Q(state, shot type)"),
                    ("q_exec", "GRU Q(state, shot type, landing)")]:
        p = np.clip(res[k], 1e-4, 1 - 1e-4)
        rows.append(dict(model=name, logloss=log_loss(y, p), auc=roc_auc_score(y, p),
                         auc_2plus_from_end=roc_auc_score(y[far], p[far])))
    # next-shot (at contact) on the baselines' targets: stroke >= 2 with a known type
    tgt = ((d.ball_round >= 2) & (d.y < N_TYPES)).values
    P = res["pi"][tgt]
    A = d.y.values[tgt]
    top1 = (P.argmax(1) == A).mean()
    top3 = (np.argsort(-P, 1)[:, :3] == A[:, None]).any(1).mean()
    nll = -np.log(np.clip(P[np.arange(len(A)), A], 1e-9, None)).mean()
    rows.append(dict(model="GRU next-shot head (at contact)", top1=top1, top3=top3, nll=nll,
                     n_targets=int(tgt.sum())))
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string())
    tab.round(4).to_csv(os.path.join(OUT, "seq_models.csv"), index=False)
    pd.to_pickle(res, os.path.join(OUT, "oof_seq.pkl"))
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
