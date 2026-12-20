"""Visual checks for the neural models (all on fold 0's held-out matches, scored by the fold-0
model, which never trained on them).

  court_view.png      one held-out rally: predicted landing density (all types, weighted by
                      P(type)) vs the actual landing, with the top-3 predicted types
  embeddings.png      B's stroke latents z (PCA), one panel per shot family highlighted
  vq_codes.png        B2's learned shot vocabulary: where the most used codes land
Usage: python scripts/nn_figures.py <court config> <B config> <B2 config>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.run_nn as R  # noqa: E402
from rallychain.data import N_TYPES, SHOT_TYPES  # noqa: E402
from rallychain.nn.seq import MID_X, NET_Y, SX, SY  # noqa: E402

BLUE, GRAY, INK, INK2 = "#257de0", "#c8c8c8", "#191919", "#666666"
OUT = "results/figures"
FAMILIES = {
    "serve": ["short service", "long service"],
    "net": ["net", "short return", "cross net", "net kill"],
    "push / lift": ["push", "lift", "long return"],
    "drive": ["drive", "driven flight", "back-court drive", "defensive return drive"],
    "clear": ["clear"],
    "smash": ["smash", "half smash"],
    "drop": ["drop", "passive drop"],
}


def setup():
    rs = R.load_rallies(); mi = {}
    for r in rs:
        if r.match not in mi:
            mi[r.match] = (len(mi), sorted(set(r.hitter) | set(r.opponent))[0])
    return rs, mi


def fold0_model(name, rs, mi):
    cfg = dict(R.CONFIGS[name])
    tr = [r for r in rs if r.fold != 0]
    tm = np.unique([r.match for r in tr]); rng = np.random.default_rng(0)
    es_m = set(rng.choice(tm, max(1, len(tm) // 10), replace=False))
    fit = [r for r in tr if r.match not in es_m]
    players = sorted({p for r in fit for p in np.concatenate([r.hitter, r.opponent])})
    pids = {p: i + 1 for i, p in enumerate(players)}
    cfg["pretrain"] = 0  # weights come from the checkpoint
    m = R.build_model(cfg, len(players), fit, mi, pids, 0)
    m.load_state_dict(torch.load(f"results/oof/nn_{name}_fold0.pt"))
    m.eval()
    return m, pids, cfg


def draw_court(ax):
    ax.add_patch(Rectangle((25, 150), 300, 660, fill=False, lw=1, ec=INK2))
    ax.plot([25, 325], [NET_Y, NET_Y], color=INK, lw=1.5)
    for y in (NET_Y - 46.5, NET_Y + 46.5):  # short service lines (1.98 m ~ 99 units / 2)
        ax.plot([25, 325], [y, y], color=GRAY, lw=0.6)
    ax.plot([175, 175], [150, NET_Y - 46.5], color=GRAY, lw=0.6)
    ax.plot([175, 175], [NET_Y + 46.5, 810], color=GRAY, lw=0.6)
    ax.set_xlim(0, 350); ax.set_ylim(830, 130); ax.set_aspect("equal"); ax.axis("off")


def to_court(u, v, flip):
    x, y = u * SX + MID_X, v * SY + NET_Y
    return (2 * MID_X - x, 2 * NET_Y - y) if flip else (x, y)


def court_view(name, rs, mi):
    m, pids, cfg = fold0_model(name, rs, mi)
    te = [r for r in rs if r.fold == 0 and 9 <= len(r.y) <= 12 and r.is_target.sum() >= 8
          and not np.isnan(r.land).any()]
    r = te[len(te) // 3]
    sub = [q for q in rs if q.match == r.match]  # whole match, so the memory sees earlier rallies
    b = R.extras(sub, R.collate(sub, pids), mi)
    k = sub.index(r)
    with torch.no_grad():
        P, h = m.predict(b)
    P, h = P[k:k + 1], h[k:k + 1]
    # grid in the hitter frame
    gx, gy = np.meshgrid(np.linspace(-1.1, 1.1, 90), np.linspace(-1.1, 1.1, 180))
    G = torch.tensor(np.stack([gx, gy], -1), dtype=torch.float32)
    js = [j for j in range(len(r.y)) if r.is_target[j]][:8]
    fig, axes = plt.subplots(1, len(js), figsize=(2.3 * len(js), 5.6))
    from rallychain.nn.seq import add_frames  # noqa: F401
    for ax, j in zip(axes, js):
        draw_court(ax)
        hj = h[0, j]
        dens = np.zeros(gx.shape)
        for t in range(N_TYPES):
            logw, mu, sig = m.head.mixture(hj, torch.tensor(t))
            z = (G.unsqueeze(-2) - mu) / sig
            lp = (-0.5 * (z ** 2).sum(-1) - torch.log(sig).sum(-1)) + logw
            dens += P[0, j, t].item() * torch.logsumexp(lp, -1).exp().detach().numpy()
        pu, pv = r.con_num[j, 0], r.con_num[j, 1]
        flip = FLIPS[r.idx[j]]  # true court orientation of this stroke's hitter
        X, Y = to_court(gx, gy, flip)
        ax.contourf(X, Y, dens / dens.max(), levels=[0.1, 0.25, 0.5, 0.75, 1.0],
                    colors=["#dbe9fb", "#a9cdf5", "#6aa8ec", "#257de0"], alpha=0.9)
        lx, ly = to_court(r.land[j, 0], r.land[j, 1], flip)
        ax.plot(lx, ly, "x", color=INK, ms=10, mew=2.5)
        hx, hy = to_court(pu, pv, flip)
        ax.plot(hx, hy, "o", color="#f47230", ms=8, mec="white", mew=1.5)
        top = np.argsort(-P[0, j].numpy())[:3]
        txt = "\n".join(f"{SHOT_TYPES[t]} {P[0, j, t]:.0%}" for t in top)
        ok = "correct" if top[0] == r.y[j] else ("top-3" if r.y[j] in top else "miss")
        ax.set_title(f"stroke {j + 1}: {SHOT_TYPES[r.y[j]]}\n({ok})", fontsize=9, color=INK)
        ax.text(175, 845, txt, ha="center", va="top", fontsize=8, color=INK2)
    fig.suptitle(f"Held-out rally ({r.match[:40]}..., set/rally {r.rid.split('_')[-2]}/{r.rid.split('_')[-1]}), "
                 f"model {name}. Blue = predicted landing density, x = actual landing, orange = hitter",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(f"{OUT}/court_view_{name}.png", dpi=130)
    plt.close(fig)


def latents(name, rs, mi, vq=False):
    m, pids, cfg = fold0_model(name, rs, mi)
    te = [r for r in rs if r.fold == 0]
    Z, Y, IDX, LAND = [], [], [], []
    with torch.no_grad():
        for sub, b in R.batches(te, 256, None, False, mi, pids, shuffle=False):
            v = ~b["pad"]
            z, idx, _ = m.ae.encode(b["self_cat"][v], b["self_num"][v], b["self_known"][v])
            Z.append(z.numpy()); Y.append(b["self_cat"][v][:, 0].numpy())
            IDX.append(idx.numpy() if idx is not None else np.zeros(len(z), int))
            LAND.append(b["self_num"][v][:, 2:4].numpy() * np.where(b["self_known"][v][:, 1:2].numpy() > 0, 1, np.nan))
    Z, Y, IDX, LAND = map(np.concatenate, (Z, Y, IDX, LAND))
    if not vq:
        Zc = Z - Z.mean(0)
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        E = Zc @ Vt[:2].T
        ev = (S[:2] ** 2 / (S ** 2).sum())
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
        for ax, (fam, types) in zip(axes.flat, FAMILIES.items()):
            ids = [SHOT_TYPES.index(t) for t in types]
            sel = np.isin(Y, ids)
            ax.scatter(E[~sel, 0], E[~sel, 1], s=2, c=GRAY, alpha=0.3, lw=0)
            ax.scatter(E[sel, 0], E[sel, 1], s=3, c=BLUE, alpha=0.5, lw=0)
            ax.set_title(f"{fam} ({sel.sum():,} strokes)", fontsize=10, color=INK)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRAY)
        ax = axes.flat[-1]
        unk = Y == N_TYPES
        ax.scatter(E[~unk, 0], E[~unk, 1], s=2, c=GRAY, alpha=0.3, lw=0)
        ax.scatter(E[unk, 0], E[unk, 1], s=4, c=BLUE, alpha=0.7, lw=0)
        ax.set_title(f"unknown type ({unk.sum():,})", fontsize=10, color=INK); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Stroke latents z (32-d) from the autoencoder in {name}, first two principal components "
                     f"({ev[0]:.0%} + {ev[1]:.0%} of variance). Held-out fold-0 strokes; blue = highlighted family",
                     fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(f"{OUT}/embeddings_{name}.png", dpi=130); plt.close(fig)
        return
    # VQ codes: usage, purity, and where the top codes land
    cnt = np.bincount(IDX, minlength=128)
    used = (cnt > 0).sum()
    top = np.argsort(-cnt)[:16]
    fig, axes = plt.subplots(2, 8, figsize=(17, 10.5))
    for ax, c in zip(axes.flat, top):
        sel = IDX == c
        draw_court(ax)
        L = LAND[sel]; L = L[~np.isnan(L[:, 0])]
        x, y = L[:, 0] * SX + MID_X, L[:, 1] * SY + NET_Y
        ax.scatter(x, y, s=3, c=BLUE, alpha=0.35, lw=0)
        yy = Y[sel]; tc = np.bincount(yy, minlength=N_TYPES + 1)
        t2 = np.argsort(-tc)[:2]
        lab = "\n".join(f"{(SHOT_TYPES + ['unknown'])[t]} {tc[t] / sel.sum():.0%}" for t in t2 if tc[t])
        ax.set_title(f"code {c}: {sel.sum():,} strokes\n{lab}", fontsize=8, color=INK)
    fig.suptitle(f"B2 learned shot vocabulary: the 16 most used of {used} active codes (of 128). "
                 "Dots = where strokes with that code land, hitter at the bottom. Held-out fold-0 strokes.",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
    fig.savefig(f"{OUT}/vq_codes_{name}.png", dpi=130); plt.close(fig)
    # purity: how much of the type does the code explain
    H = 0.0
    for c in np.unique(IDX):
        p = np.bincount(Y[IDX == c], minlength=N_TYPES + 1) / (IDX == c).sum()
        H += (IDX == c).mean() * -(p[p > 0] * np.log(p[p > 0])).sum()
    p = np.bincount(Y, minlength=N_TYPES + 1) / len(Y)
    H0 = -(p[p > 0] * np.log(p[p > 0])).sum()
    print(f"VQ: {used} active codes; H(type)={H0:.2f} nats, H(type|code)={H:.2f}")


if __name__ == "__main__":
    from rallychain.tasks import dev_strokes
    from rallychain.nn.seq import add_frames
    d = add_frames(dev_strokes())
    FLIPS = dict(zip(d.index, d.flip))
    rs, mi = setup()
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    if a[0] != "-":
        court_view(a[0], rs, mi)
    if len(a) > 1 and a[1] != "-":
        latents(a[1], rs, mi)
    if len(a) > 2:
        latents(a[2], rs, mi, vq=True)
