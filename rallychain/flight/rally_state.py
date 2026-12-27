"""The 3D rally at one moment as a row of numbers, for tree models: P(the asked player wins the rally).

Both players' feet and joints now and up to 1 s back, the shuttle's place and speed, the last four finished flights, and what
each player did so far in the rally (average flight, metres run). Nothing after the step: the flight in the air is
only known through the live fit, a flight counts once the next hit has ended it. No shot types, names or scores.
Seen from the asked player's side (court rotated for the far player), so x + = their right, y negative = their half.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .seq import FLIGHT


def state(Z, step, far):
    """Z: scripts/eval/win_prep.py output. step: row of the live track (-1 = none), far: the asked player is the far one."""
    n = len(step); i = np.maximum(step, 0); g = np.where(far, -1.0, 1.0)[:, None]; one = np.ones(n); me = far.astype(int); F = {}
    st = Z["st"][np.searchsorted(Z["st"], i, "right") - 1]; X, feet = Z["X"], Z["feet"]; h = Z["hit"][i]

    def put(k, a):
        a = np.asarray(a, float).reshape(n, -1)
        for j in range(a.shape[1]):
            F[f"{k}{j}" if a.shape[1] > 1 else k] = a[:, j]
    for who, p in (("me", me), ("op", 1 - me)):
        f = feet[i, p] * g; put(f"{who}_feet", f); put(f"{who}_centre", np.hypot(f[:, 0], np.abs(f[:, 1]) - 3.6))
        for k in (2, 5, 10):
            q = np.where((i - k >= st)[:, None], feet[np.maximum(i - k, 0), p] * g, np.nan); put(f"{who}_d{k}_", f - q); put(f"{who}_v{k}", np.linalg.norm(f - q, axis=1))
        put(f"{who}_body", Z["body"][i, p] * np.c_[g, one][:, None])
    s = Z["shuttle"][i, :6] * np.c_[g, g, one, g, g, one]; w = Z["sight"][i]; w = np.where(far[:, None], w[:, [2, 3, 0, 1]], w) * np.c_[g, one, g, one]
    put("shuttle", s); put("fit_err", Z["shuttle"][i, 6]); put("since", Z["since"][i]); put("sight", w); put("seen", Z["seen"][i]); put("shuttle_to_me", np.linalg.norm(s[:, :2] - feet[i, me] * g, axis=1))
    rid = X.rally_id.to_numpy(); first = np.searchsorted(np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]]), np.arange(len(X)), "right") - 1; first = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])[first]
    by_far = (X.side == "far").to_numpy(); fr, fps = X.frame.to_numpy(float), X.fps.to_numpy(float); V = np.where(X.usable.to_numpy()[:, None], X[FLIGHT].to_numpy(float), np.nan); E = X[["end_x", "end_past", "end_z", "f3_apex", "f3_dur"]].to_numpy(float)
    on = h >= 0; hh = np.maximum(h, 0); put("n_hits", np.where(on, hh - first[hh] + 1, 0)); put("last_by_me", np.where(on, by_far[hh] == far, np.nan))
    for lag in (1, 2, 3, 4):
        j = hh - lag; k = on & (j >= first[hh]); j = np.maximum(j, 0); put(f"flight{lag}_", np.where(k[:, None], V[j], np.nan))
        e = np.where(k[:, None], E[j], np.nan); e[:, 0] *= g[:, 0]; put(f"end{lag}_", e); put(f"gap{lag}", np.where(k, (fr[j + 1] - fr[j]) / fps[j], np.nan))
    # each side's finished flights so far: height, speed, elevation, sideways angle, contact depth, share hit downward, end height, duration
    Q = np.c_[V[:, 2:5], np.abs(V[:, 5]), V[:, 1], np.where(np.isfinite(V[:, 4]), V[:, 4] < 0, np.nan), E[:, 2], E[:, 4]]; avg = []
    for side in (False, True):
        m = (by_far == side)[:, None] & np.isfinite(Q); z = np.zeros((1, Q.shape[1])); S, N = np.r_[z, np.cumsum(np.where(m, Q, 0), 0)], np.r_[z, np.cumsum(m, 0)]; N = N[hh] - N[first[hh]]
        avg.append(np.where(on[:, None] & (N > 0), (S[hh] - S[first[hh]]) / np.maximum(N, 1), np.nan))
    put("avg_me", np.where(far[:, None], avg[1], avg[0])); put("avg_op", np.where(far[:, None], avg[0], avg[1]))
    run = np.zeros((len(feet), 2)); run[1:] = np.linalg.norm(feet[1:] - feet[:-1], axis=-1); run[~(run < 1)] = 0; run[Z["st"]] = 0; run = np.cumsum(run, 0)     # over 10 m/s = a tracking jump
    for who, p in (("me", me), ("op", 1 - me)):
        put(f"{who}_run", run[i, p] - run[st, p]); put(f"{who}_run2s", run[i, p] - run[np.maximum(i - 20, st), p])
    T = pd.DataFrame(F).astype(np.float32); T["run_gap"] = T.me_run - T.op_run; T["seconds"] = (i - st) / 10; T[step < 0] = np.nan; return T
