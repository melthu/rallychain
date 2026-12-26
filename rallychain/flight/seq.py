"""Rallies as sequences of 3D flights, read from the video export (x̂ CSV with f3_* columns).

One row per predicted hit. A flight is 6 numbers in the HITTER'S frame (court rotated 180 degrees for the
far player, so the hitter always hits "up" the court):
  u      sideways contact position, metres from the centre line, + = hitter's right
  d      contact distance from the net, metres (hitter's own half is positive)
  z      contact height, metres
  logv   log launch speed (m/s)
  elev   launch elevation, radians, + = up
  azim   launch direction, radians, 0 = straight at the net, + = hitter's right

Every target is a ShuttleSet label stroke (t >= 2, known type), the same rows as scripts/eval/xhat_gap.py.
A target matched to an x̂ hit (+-3 frames) is a query at that hit. A target the video missed is a query
after the x̂ hits before its label frame, with no contact information.

Causality: the state at hit k uses flights < k and both players' feet at hit k. Flight j is fitted from hit j to
the next predicted hit only, so for a matched target nothing after the hit is seen. For a missed target the last
flight's fit runs past the missed hit, so that flight is blanked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..eval.scorers import match_strokes

G, VT = 9.81, 6.7            # as perception/physics.py: quadratic drag, terminal speed
U = 330.0 / 6.7              # ShuttleSet court units per metre (court x 25..325+, net y 480)
CX_M, NET_M = 6.1 / 2, 6.7   # centre line and net in the fits' metres
FLIGHT = ["u", "d", "z", "logv", "elev", "azim"]
STATE = ["me_u", "me_d", "op_u", "op_d", "dt", "in_endz", "in_endu", "in_endd", "same_side", "first"]


def simulate(x0, v0, t=None, dt=1 / 120, tmax=5.0, planes=True):
    """Batched flight with quadratic drag. x0, v0 (N,3) with axis 1 = depth, net at depth 0 if planes.
    Returns dict: floor (N,2) point where z reaches 0, t_floor (N,), net_z (N,) height when depth crosses 0
    (NaN if never), at_t (N,3) position at time t if t is given."""
    p, v = np.array(x0, float), np.array(v0, float)
    n = len(p); k = G / VT ** 2; g = np.array([0.0, 0.0, -G])
    floor = np.full((n, 2), np.nan); tf = np.full(n, np.nan); netz = np.full(n, np.nan)
    at = np.full((n, 3), np.nan)

    def acc(w):
        return g - k * np.linalg.norm(w, axis=1, keepdims=True) * w

    for i in range(int(tmax / dt)):
        vm = v + 0.5 * dt * acc(v)
        pn, vn = p + dt * vm, v + dt * acc(vm)
        if t is not None:
            now = (t >= i * dt) & (t < (i + 1) * dt)
            at[now] = (p + (t[:, None] / dt - i) * (pn - p))[now]
        cross = np.isnan(netz) & np.isnan(tf) & (np.sign(p[:, 1]) != np.sign(pn[:, 1]))
        if cross.any():
            a = p[cross, 1] / (p[cross, 1] - pn[cross, 1])
            netz[cross] = p[cross, 2] + a * (pn[cross, 2] - p[cross, 2])
        hit = np.isnan(tf) & (pn[:, 2] <= 0)
        if hit.any():
            a = np.clip(p[hit, 2] / np.maximum(p[hit, 2] - pn[hit, 2], 1e-9), 0, 1)
            floor[hit] = p[hit, :2] + a[:, None] * (pn[hit, :2] - p[hit, :2])
            tf[hit] = (i + a) * dt
        p, v = pn, vn
        if t is None and not np.isnan(tf).any():
            break
    return dict(floor=floor, t_floor=tf, net_z=netz, at_t=at)


def flight_vec(F):
    """(N,6) flights -> x0, v0 in the hitter's frame with axis 1 = depth past the net (contact is negative)."""
    F = np.asarray(F, float); s = np.exp(F[:, 3]); c = s * np.cos(F[:, 4])
    return (np.c_[F[:, 0], -F[:, 1], F[:, 2]], np.c_[c * np.sin(F[:, 5]), c * np.cos(F[:, 5]), s * np.sin(F[:, 4])])


def hits_table(x: pd.DataFrame) -> pd.DataFrame:
    """x̂ rows + flight numbers (hitter's frame), end point of the flight in the NEXT hitter's reach, feet."""
    x = x.sort_values(["match", "set", "rally", "frame"], kind="stable").reset_index(drop=True)
    x["rally_id"] = x.match + "_" + x.set.astype(str) + "_" + x.rally.astype(str)
    far = (x.side == "far").to_numpy(); s = np.where(far, -1.0, 1.0)   # near player's right = +x
    vx, vd = x.f3_vlat.to_numpy(float), x.f3_vdepth.to_numpy(float)
    vz = x.f3_speed.to_numpy(float) * np.sin(np.radians(x.f3_elev.to_numpy(float)))
    ok = np.isfinite(vx) & np.isfinite(x.f3_land_t.to_numpy(float))
    # contact x is not exported: landing x minus the simulated sideways travel up to the landing time
    x0 = np.full(len(x), np.nan)
    if "f3_x0" in x:
        x0 = x.f3_x0.to_numpy(float)
    else:
        z0 = x.f3_z0.to_numpy(float)
        r = simulate(np.c_[np.zeros(ok.sum()), np.zeros(ok.sum()), z0[ok]], np.c_[vx, vd, vz][ok],
                     t=x.f3_land_t.to_numpy(float)[ok], tmax=8.0)
        x0[ok] = x.f3_land_x.to_numpy(float)[ok] - r["at_t"][:, 0]
    x["u"] = s * (x0 - CX_M); x["d"] = x.f3_hit_dnet; x["z"] = x.f3_z0
    x["logv"] = np.log(np.maximum(x.f3_speed.to_numpy(float), 0.5)); x["elev"] = np.radians(x.f3_elev)
    x["azim"] = np.arctan2(s * vx, vd)
    x["end_x"], x["end_past"], x["end_z"] = x.f3_end_x - CX_M, x.f3_end_dnet, x.f3_endz
    for who, c in (("me", "player_location"), ("op", "opponent_location")):
        x[f"{who}_u"] = s * (x[f"{c}_cx"] - 175.0) / U
        x[f"{who}_d"] = (1 if who == "me" else -1) * s * (x[f"{c}_cy"] - 480.0) / U
    F = x[FLIGHT].to_numpy(float)
    fit_ok = x.f3_rms.to_numpy() <= 30
    if "f3_med_px_toland" in x:   # rally-ending flights: the fit's frames after the shuttle is down don't count
        last = x.groupby("rally_id").cumcount(ascending=False).to_numpy() == 0
        fit_ok = np.where(last, x.f3_med_px_toland.to_numpy() <= 15, fit_ok)
    x["usable"] = (np.isfinite(F).all(1) & fit_ok & (x.f3_nvis.to_numpy() >= 5)
                   & (np.abs(vd) < 109) & (np.abs(x.u) < 5) & (x.d > -1) & (x.d < 9))
    return x


def label_rate(x):
    """Label frames per second of each match, from the flight durations (frames to next hit / seconds)."""
    gap = x.groupby("rally_id").frame.diff(-1).abs()
    r = (gap / (x.f3_dur - 1 / 30)).where((x.f3_dur > 0.8) & (x.f3_dur < 1.8))
    x["fps"] = x.match.map(r.groupby(x.match).median())
    return x


def queries(lab: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """One row per target: lab_idx, rally_id, hit (row of x, or -1), n_hist (hits before it), first row of the rally."""
    xg = {k: g.index.to_numpy() for k, g in x.groupby("rally_id", sort=False)}
    fr = x.frame.to_numpy(float); rows = []
    for rid, g in lab.groupby("rally_id", sort=False):
        ix = xg.get(rid, np.array([], int))
        mj = {j: i for i, j in match_strokes(list(fr[ix]), list(g.frame_num), 3)} if len(ix) else {}
        for j, (li, t, f) in enumerate(zip(g.index, g.is_target, g.frame_num)):
            if t:
                hit = ix[mj[j]] if j in mj else -1
                rows.append((li, rid, hit, mj[j] if j in mj else int((fr[ix] < f - 0.5).sum()), ix[0] if len(ix) else -1))
    return pd.DataFrame(rows, columns=["lab_idx", "rally_id", "hit", "n_hist", "start"])


def _state(x, k, start, contact=True, fps=None):
    """State numbers of the hit k (row of x) from its hitter's side."""
    s = np.full(len(STATE), np.nan); s[9] = float(k == start)
    if contact:
        s[:4] = x["me_u"][k], x["me_d"][k], x["op_u"][k], x["op_d"][k]
    if k > start:
        j = k - 1; same = x["side"][j] == x["side"][k] if contact else False
        s[8] = float(same)
        if contact:
            s[4] = min((x["frame"][k] - x["frame"][j]) / x["fps"][k], 4.0)
            sg = -1.0 if x["side"][k] == "far" else 1.0
            s[5] = x["end_z"][j]; s[6] = sg * x["end_x"][j]
            s[7] = -x["end_past"][j] if same else x["end_past"][j]
    return s


MEM = ["d", "z", "logv", "elev", "absaz"]
N_SIT = 6


def memory(x, S, shrink=4.0):
    """What this hitter did in EARLIER rallies of the same match, at each hit: the shrunk mean of their flights over all
    situations and over hits in a similar situation (contact near/mid/deep x low/high, from the incoming flight),
    plus log counts. Shrunk toward both players' mean so far in the match. (H, 2 * 5 + 2)."""
    A = np.c_[x[["d", "z", "logv", "elev"]].to_numpy(float), np.abs(x.azim.to_numpy(float))]; u = x.usable.to_numpy()
    d, z = S[:, STATE.index("me_d")], S[:, STATE.index("in_endz")]
    sit = np.where(np.isfinite(d) & np.isfinite(z), np.digitize(d, [3.0, 4.6]) * 2 + (z > 1.4), -1)
    hitter = x.hitter.to_numpy(); out = np.full((len(x), 2 * len(MEM) + 2), np.nan)
    for _, g in x.groupby("match", sort=False):
        tot, cnt = {}, {}
        for _, r in g.groupby("rally_id", sort=False):
            for k in r.index:
                h, c = hitter[k], sit[k]; na = cnt.get("all", 0)
                if na == 0:
                    continue
                base = tot["all"] / na; n1 = cnt.get(h, 0); m1 = (tot.get(h, 0) + shrink * base) / (n1 + shrink)
                nb = cnt.get(("all", c), 0); b2 = (tot.get(("all", c), 0) + shrink * base) / (nb + shrink)
                n2 = cnt.get((h, c), 0); m2 = (tot.get((h, c), 0) + shrink * b2) / (n2 + shrink)
                out[k] = np.r_[m1, m2, np.log1p(n1), np.log1p(n2)]
            for k in r.index[u[r.index]]:
                for key in ("all", hitter[k], ("all", sit[k]), (hitter[k], sit[k])):
                    tot[key] = tot.get(key, 0) + A[k]; cnt[key] = cnt.get(key, 0) + 1
    return out


def build(lab: pd.DataFrame, x: pd.DataFrame):
    """Arrays for the model.
    hits: S (H,10) state at each hit, F (H,6) flight, usable (H,), start (H,) first row of its rally
    targets: q DataFrame, y, land (N,2) label landing in the hitter's frame (u, depth past the net), miss state."""
    x = hits_table(x)
    x = label_rate(x)
    X = {c: x[c].to_numpy() for c in ["me_u", "me_d", "op_u", "op_d", "side", "frame", "end_x", "end_past", "end_z", "fps"]}
    start = x.groupby("rally_id", sort=False).rally_id.transform(lambda g: g.index[0]).astype(int).to_numpy()
    S = np.stack([_state(X, k, start[k]) for k in range(len(x))])
    q = queries(lab, x)
    L = lab.loc[q.lab_idx]
    # side of the target's hitter: the matched hit's, else the other side of the last x̂ hit
    side = np.array([X["side"][h] if h >= 0 else ("near" if n == 0 else {"near": "far", "far": "near"}[X["side"][st + n - 1]])
                     for h, n, st in zip(q.hit, q.n_hist, q.start)])
    sg = np.where(side == "far", -1.0, 1.0)
    land = np.c_[sg * (L.landing_cx.to_numpy() - 175) / U, sg * (480 - L.landing_cy.to_numpy()) / U]
    return dict(x=x, S=S, mem=memory(x, S), F=x[FLIGHT].to_numpy(float), usable=x.usable.to_numpy(), start=start, q=q,
                y=L.y.to_numpy(), fold=L.fold.to_numpy(), match=L.match.to_numpy(), land=land)
