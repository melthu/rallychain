"""Next-shot CALLS: the shot a player would name mid-rally ("straight clear", "cross drop").

mel (Dec 21): the next-shot output should be what is useful to a player, i.e. shot + direction.
A call = (shot group, direction). The 18 ShuttleSet types are still the training target of the
type models; their probabilities are summed into groups here.

Direction is relative to the lane the shuttle is hit FROM (known at contact):
  hit from a side lane:   landing in the same lane = straight, centre lane = middle, far lane = cross
  hit from the centre:    hitter's left / middle / hitter's right
Lanes = three equal lengthwise strips of the singles court (x 48..302 court units). Everything is in
the hitter's frame (rallychain.nn.seq: u = (x - 175) / 150, court rotated so the hitter is at v > 0),
where u < 0 is the hitter's left (backhand rate peaks there). The lane rule lives ONLY in
LANE_HALF_U / lane() / direction(): change it there.

The 3x3 receiving area (side lane x depth third of the receiver's half) is a separate readout.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .data import N_TYPES, SHOT_TYPES

# ---- shot groups (how players talk) ----
# mel Dec 21: replies to attacks are told apart (short return / long return / defensive return drive), and back-court
# drives apart from (mid-court) drives; mel Dec 22: groups keep the ShuttleSet names; smash and half smash stay apart (sit back vs get low).
# Checked on the 72 tuning matches: short return, long return and defensive return drive answer a
# smash, half smash or net kill 70-85% of the time; drive (3.5 m from the net) and driven flight
# (2.3 m) are mid-court, back-court drive is 5.8 m back.
GROUPS = ["clear", "drop", "smash", "half smash", "back-court drive", "net", "net kill", "push", "lift",
          "drive", "short return", "long return", "defensive return drive", "short service", "long service"]
TYPE2GROUP_NAME = {
    "clear": "clear", "drop": "drop", "passive drop": "drop", "smash": "smash", "half smash": "half smash",
    "back-court drive": "back-court drive", "net": "net", "cross net": "net", "net kill": "net kill",
    "push": "push", "lift": "lift", "drive": "drive", "driven flight": "drive",
    "short return": "short return", "long return": "long return", "defensive return drive": "defensive return drive",
    "short service": "short service", "long service": "long service",
}
G = len(GROUPS)
TYPE2GROUP = np.array([GROUPS.index(TYPE2GROUP_NAME[t]) for t in SHOT_TYPES])
M_TG = np.zeros((N_TYPES, G)); M_TG[np.arange(N_TYPES), TYPE2GROUP] = 1  # P_group = P_type @ M_TG

# ---- lanes / direction ----
SINGLES_X = (48.0, 302.0)
LANE_HALF_U = ((SINGLES_X[1] - SINGLES_X[0]) / 6) / 150.0  # centre lane = |u| < this (0.282)
D = 3
DIR_SIDE = ["straight", "middle", "cross"]
DIR_CENTRE = ["left", "middle", "right"]
# Serves (mel Dec 21): every serve goes diagonally, so their direction is "to the T / middle / wide":
# distance of the landing from the centre line, in thirds of the singles half-width. Serves are never
# a next-shot target (stroke 1), so this only names calls and labels the serve itself.
DIR_SERVE = ["to the T", "middle", "wide"]
SERVE_GROUPS = ("short service", "long service")


def lane(u):
    """0 = hitter's left, 1 = centre, 2 = hitter's right (hitter frame u)."""
    u = np.asarray(u, float)
    return np.where(u < -LANE_HALF_U, 0, np.where(u > LANE_HALF_U, 2, 1))


def from_lane(d):
    """Lane the shot is hit from: shuttle hit point, else the hitter's position (2% lack hit_u)."""
    u = d["hit_u"].to_numpy(float)
    u = np.where(np.isnan(u), d["player_location_u"].to_numpy(float), u)
    return lane(u)


def direction(fl, ll):
    """Direction index 0/1/2 from from-lane fl and landing lane ll.
    Side lane: 0 straight (same lane), 1 middle, 2 cross. Centre: 0 left, 1 middle, 2 right."""
    fl, ll = np.asarray(fl), np.asarray(ll)
    side = np.where(ll == fl, 0, np.where(ll == 1, 1, 2))
    return np.where(fl == 1, ll, side)


def lane_to_dir_matrix(fl):
    """(N,3,3) one-hot: landing lane -> direction index, per row."""
    fl = np.asarray(fl); N = len(fl)
    M = np.zeros((N, 3, D))
    for ll in range(3):
        M[np.arange(N), ll, direction(fl, np.full(N, ll))] = 1
    return M


def call_id(group, dirn):
    return np.asarray(group) * D + np.asarray(dirn)


def serve_direction(landing_u):
    a = np.abs(np.asarray(landing_u, float))
    return np.where(a < LANE_HALF_U, 0, np.where(a < 2 * LANE_HALF_U, 1, 2))


def call_name(c, fl):
    g, k = divmod(int(c), D)
    names = DIR_SERVE if GROUPS[g] in SERVE_GROUPS else DIR_CENTRE if fl == 1 else DIR_SIDE
    return f"{names[k]} {GROUPS[g]}"


def labels(d):
    """Per row: group, from-lane, landing lane, direction, call id (-1 where landing unknown)."""
    grp = TYPE2GROUP[np.minimum(d["y"].to_numpy(), N_TYPES - 1)]
    fl = from_lane(d)
    lu = d["landing_u"].to_numpy(float)
    ll = lane(lu)
    dirn = direction(fl, ll)
    is_serve = np.isin(grp, [GROUPS.index(g) for g in SERVE_GROUPS])
    dirn = np.where(is_serve, serve_direction(lu), dirn)
    c = np.where(np.isnan(lu), -1, call_id(grp, dirn))
    return dict(group=grp, from_lane=fl, land_lane=ll, dir=dirn, call=c, area=area(d["landing_u"], d["landing_v"]))


# ---- 3x3 receiving area (hitter frame: receiver's half is v in [-1, 0], baseline v = -1) ----
DEPTH_EDGES_V = (-1 / 3, -2 / 3)  # front | mid | back thirds of the half court


def area(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float)
    depth = np.where(v > DEPTH_EDGES_V[0], 0, np.where(v > DEPTH_EDGES_V[1], 1, 2))
    a = depth * 3 + lane(u)
    return np.where(np.isnan(u) | np.isnan(v), -1, a)


AREA_NAMES = [f"{dp} {sd}" for dp in ["front", "mid", "back"] for sd in ["left", "centre", "right"]]

# ---- converting a type model (+ landing mixtures) to calls ----
_U_EDGES = np.array([-np.inf, -LANE_HALF_U, LANE_HALF_U, np.inf])
_V_EDGES = np.array([np.inf, DEPTH_EDGES_V[0], DEPTH_EDGES_V[1], -np.inf])  # front, mid, back


def _mix_cells(mix, edges, dim, desc=False):
    """P(cell | type) for each type from per-type diagonal Gaussian mixtures.
    mix (N,T,K,5) = [log w, mu_u, mu_v, sig_u, sig_v]. Returns (N,T,len(edges)-1)."""
    w = np.exp(mix[..., 0]); mu = mix[..., 1 + dim]; sg = mix[..., 3 + dim]
    cdf = ndtr((edges[None, None, None, :] - mu[..., None]) / sg[..., None])  # (N,T,K,E)
    cell = (cdf[..., :-1] - cdf[..., 1:]) if desc else (cdf[..., 1:] - cdf[..., :-1])
    return (w[..., None] * cell).sum(2)


def lane_given_type(mix):
    return _mix_cells(mix, _U_EDGES, 0)


def calls_from_types(P_type, P_lane_type, fl):
    """P(call) (N, G*3) from P(type) (N,18), P(landing lane | type) (N,18,3) and from-lane (N,)."""
    P_dir_type = np.einsum("ntl,nld->ntd", P_lane_type, lane_to_dir_matrix(fl))  # (N,18,3)
    return calls_from_dir(P_type, P_dir_type)


def calls_from_dir(P_type, P_dir_type):
    """P(call) from P(type) and P(direction | type) (N,18,3)."""
    J = P_type[..., None] * P_dir_type                    # (N,18,3)
    return np.einsum("ntd,tg->ngd", J, M_TG).reshape(len(P_type), G * D)


def area_from_types(P_type, mix):
    """P(3x3 area) (N,9) from P(type) and per-type mixtures (u and v treated per component)."""
    w = np.exp(mix[..., 0])
    pu = ndtr((_U_EDGES[None, None, None, :] - mix[..., 1, None]) / mix[..., 3, None])
    pu = pu[..., 1:] - pu[..., :-1]                       # (N,T,K,3) lanes
    pv = ndtr((_V_EDGES[None, None, None, :] - mix[..., 2, None]) / mix[..., 4, None])
    pv = pv[..., :-1] - pv[..., 1:]                       # (N,T,K,3) depth
    cell = (w[..., None, None] * pv[..., :, None] * pu[..., None, :]).sum(2)  # (N,T,3,3)
    A = (P_type[..., None, None] * cell).sum(1).reshape(len(P_type), 9)
    return A / A.sum(1, keepdims=True)
