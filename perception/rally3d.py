"""3D rally from perception outputs: court (metres), pseudo-3D poses (2D keypoints back-projected onto a vertical plane
through each player's feet), physics-fit shuttle path per flight. build(match, S) with S = predicted strokes
(columns set, rally, src_frame, side). Returns per-rally dicts + stage checks (reprojection, physics plausibility)."""
import os, numpy as np, pandas as pd
import camera, physics, framefeat
U = camera.U
def c2m(cx, cy): return (np.asarray(cx) - 25) / U, (np.asarray(cy) - 150) / U

CHAIN, W_END = False, 10.0
LAST_CUT = True
JOINT = True   # refit the rally jointly with shared contacts (physics.fit_joint)   # last flight: cut the track where the shuttle stops moving   # CHAIN: next flight starts at this flight's fitted end (shared contact point)
def build(match, S, rallies=None, pose_stride=1):
    W = f'{framefeat.WORK}/{match}'; H = np.load(f'{W}/H.npy'); cam = camera.calibrate(H)
    F = framefeat.load(match); Pz = np.load(f'{W}/pose.npz'); kp, feet = Pz['kp'], Pz['feet']
    fps = float(open(f'{W}/fps.txt').read().split()[0]); dt = 1 / fps
    sx, sy, vis = F.sx.values * framefeat.IMG_W, F.sy.values * framefeat.IMG_H, F.vis.values > 0
    raw = pd.read_csv(f'{W}/rallies_ball.csv').set_index('Frame').reindex(range(len(F)))
    rvis = raw.Visibility.fillna(0).values > 0; rx, ry = raw.X.values, raw.Y.values
    idx_of = pd.Series(np.arange(len(F)), index=F.src_frame.values)
    out, checks = [], []
    for (s, r), Sr in S.groupby(['set', 'rally']):
        if rallies is not None and (s, r) not in rallies: continue
        seg_idx = np.where((F.set.values == s) & (F.rally.values == r))[0]
        if not len(seg_idx): continue
        hits = [int(idx_of[f]) for f in Sr.sort_values('src_frame').src_frame if f in idx_of.index]
        sides = list(Sr.sort_values('src_frame').side)
        def feet_m(i, side):
            sl = 0 if side == 'near' else 1; x, y = feet[i, sl]
            if not np.isfinite(x):  # nearest frame with this player
                j = np.where(np.isfinite(feet[seg_idx, sl, 0]))[0]
                if not len(j): return np.array([3.05, 3.0 if side == 'far' else 10.4])
                k = seg_idx[j[np.argmin(np.abs(seg_idx[j] - i))]]; x, y = feet[k, sl]
            return np.array(c2m(x, y), float)
        flights = []; prev_end = None; segs = []
        for k, i0 in enumerate(hits):
            land_m = None
            i1 = hits[k + 1] if k + 1 < len(hits) else None
            end = i1 if i1 is not None else min(seg_idx[-1], i0 + int(3 * fps))
            if end - i0 < 3: continue
            uv = np.c_[rx[i0:end + 1], ry[i0:end + 1]]; v = rvis[i0:end + 1].copy()
            # drop isolated jumps (tracker switching to another bright object)
            jump = np.r_[False, np.linalg.norm(np.diff(uv, axis=0), axis=1) > 90] & v & np.r_[False, v[:-1]]
            v &= ~jump
            if i1 is None:  # last flight: keep the track up to the first long gap
                gap = np.where(~v)[0]; gap = gap[gap > 3]
                if len(gap) > 2: cut = gap[2]; uv, v = uv[:cut], v[:cut]
                if LAST_CUT:   # ...and stop where the shuttle comes to rest (landed / picked up): the track after that is not flight
                    vi = np.where(v)[0]; stop = len(uv)
                    for a_, b_ in zip(vi[3:], vi[:-3]):
                        if a_ > 6 and np.linalg.norm(uv[a_] - uv[b_]) < 3 * (a_ - b_) / 3 + 2: stop = a_; break
                    rest = stop < len(uv); stop = min(stop, int(1.6 * fps)); uv, v = uv[:stop], v[:stop]
                    if rest and v[-1]:   # resting pixel is on the floor: its court point (z=0) pins the flight's depth
                        q = H @ np.r_[uv[-1], 1.0]; land_m = np.r_[c2m(q[0] / q[2], q[1] / q[2]), 0.0]
            fh = feet_m(i0, sides[k]); p_hit = physics.plane_point(cam, (sx[i0], sy[i0]), fh) if np.isfinite(sx[i0]) else np.r_[fh, 1.5]
            p_hit[2] = np.clip(p_hit[2], 0.05, 3.5)
            chained = CHAIN and prev_end is not None and prev_end[0] == i0
            if chained: p_hit = prev_end[1].copy(); p_hit[2] = np.clip(p_hit[2], 0.06, 3.7)
            p_end = None
            if i1 is not None:
                fr = feet_m(i1, sides[k + 1]); p_end = physics.plane_point(cam, (sx[i1], sy[i1]), fr) if np.isfinite(sx[i1]) else np.r_[fr, 1.5]
                p_end[2] = np.clip(p_end[2], 0.05, 3.5)
            if p_end is None and land_m is not None and np.all(np.abs(land_m[:2] - [3.05, 6.7]) < [5, 9]): p_end = land_m
            if v.sum() < 3: continue
            ft = physics.fit(cam, uv, v, dt, p_hit, p_end, w_end=W_END, fix_start=chained)
            P = ft['P']; prev_end = (end, P[-1].copy()) if i1 is not None else None
            if i1 is None:  # last flight: stop where it reaches the floor
                below = np.where(P[:, 2] <= 0)[0]
                if len(below): P = P[:below[0] + 1]; P[-1, 2] = 0
            segs.append(dict(uv=uv.astype(float), vis=v, p_hit=p_hit, p_end=p_end, p0=ft['p0'], v0=ft['v0'], i0=int(i0), end=end, last=i1 is None))
            flights.append(dict(i0=int(i0), n=len(P), P=P.round(3).tolist(), rms_px=ft['rms_px'], speed0=ft['speed0'], side=sides[k]))
            checks.append(dict(match=match, set=s, rally=r, k=k, rms_px=ft['rms_px'], med_px=ft['med_px'], speed0=ft['speed0'],
                               z0=float(ft['p0'][2]), last=i1 is None, land_x=float(P[-1, 0]), land_y=float(P[-1, 1])))
        if JOINT and len(segs) > 1:
            for a_, b_ in zip(segs[:-1], segs[1:]): a_['joins'] = a_['end'] == b_['i0']
            js = segs
            if segs[-1]['last']:   # the rally's last shot keeps its own fit (landing pin); the others join onto its start
                js = segs[:-1]; js[-1] = dict(js[-1], joins=False, end_target=np.array(flights[-1]['P'][0]) if js[-1]['joins'] else None)
            for fl, Pj in zip(flights, physics.fit_joint(cam, js, dt)): fl['P'] = Pj.round(3).tolist(); fl['n'] = len(Pj)
        frames = []
        for i in seg_idx[::pose_stride]:
            pl = []
            for sl, side in [(0, 'near'), (1, 'far')]:
                if not np.isfinite(feet[i, sl, 0]): pl.append(None); continue
                fm = np.array(c2m(*feet[i, sl])); K3 = []
                for j in range(17):
                    u, vv, c = kp[i, sl, j]
                    K3.append(physics.plane_point(cam, (u, vv), fm).round(3).tolist() if c > 0.3 else None)
                pl.append(dict(side=side, feet=fm.round(3).tolist(), kp=K3))
            frames.append(dict(i=int(i), players=pl))
        out.append(dict(set=int(s), rally=int(r), fps=fps, start=int(seg_idx[0]), hits=[int(h) for h in hits], flights=flights, frames=frames))
    return dict(match=match, camera=dict(f=cam['f'], C=cam['C'].tolist()), rallies=out), pd.DataFrame(checks)
