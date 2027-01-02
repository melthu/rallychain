"""3D rally from reconstruction outputs: court (metres), pseudo-3D poses (2D keypoints back-projected onto a vertical plane
through each player's feet), physics-fit shuttle path per flight. build(match, S) with S = predicted strokes
(columns set, rally, src_frame, side). Returns per-rally dicts + stage checks (reprojection, physics plausibility)."""
import os, numpy as np, pandas as pd
import camera, physics, framefeat
U = camera.U
def c2m(cx, cy): return (np.asarray(cx) - 25) / U, (np.asarray(cy) - 150) / U

CHAIN, W_END = False, 10.0
LAST_CUT = True
LAST_V2 = True   # rally's last shot: physics.fit_last (stops in the net or on the floor) on the track up to the first 10-frame gap,
                 # carried on by physics until it is at rest (adopted 2026-12-24: last-shot landing 2.2-3.2 m -> 0.5-0.9 m on 3 held-out matches)
MB3D = None   # dir of MotionBERT 3D joints (<match>_mb3d.npz): contact prior from the racket-side wrist
FEW = 0   # last flight with fewer tracked points than this: stop at the last tracked point instead of extrapolating
BRIDGE = 0   # last flight: keep the track across gaps up to this many frames (the shuttle often reappears near its landing)
ANKLE_Z = 0.0   # >0 (or a (near, far) pair): the front-ankle point is cast to this height with the camera instead of mapped onto the floor by H
HIGH_FOOT = 1.8   # adopted 2026-12-26; z: a contact higher than z (from the front-ankle plane) uses the plane through the mean feet instead (overheads are hit above the body, not over the front foot)
GROUND_WIN = 8   # adopted 2026-12-26; frames: for a near-side high contact, take the feet closest to the camera within +-GROUND_WIN frames (feet on the ground before takeoff or after landing; an airborne ankle projects toward the net)
HIGH_W = 10.0   # adopted 2026-12-26; contact-prior weight multiplier in the whole-rally refit for contacts higher than HIGH_FOOT (or 1.8 m)
REACH = (0.5, 1.5)   # adopted 2026-12-26; (r, z1): low contacts are reached in front of the feet: move the hitter plane r*(1 - z/z1) m toward the net (z = contact height from the feet plane, none above z1)
ANKLE_PX = None   # (near, far): move the ankle pixel down by this share of the player's box height before mapping (pose keypoints sit above the sole, more on the small far player)
FRONT_FOOT = True   # contact plane through the hitter's front ankle (closest to the net) instead of the feet midpoint
WRIST = None   # callable(match, frame row i0, side) -> hitter's 3D wrist at the hit frame (or None); used with physics.CONTACT_W
SERVE_Z = None   # m (e.g. 1.1): the rally's first flight is a serve, hit below 1.15 m (BWF fixed-height service). When the hitter-plane
                 # point at the hit frame is higher than SERVE_Z + 0.3, the hit frame is late (the tracker picks the shuttle up only after it
                 # leaves the racket): the start moves back 0..SERVE_BACK frames with the start prior at SERVE_Z; the smallest shift whose
                 # fitted start is at most SERVE_Z + 0.1 m wins (none: no change), and the joint refit keeps that contact within SERVE_Z -0.5/+0.2 m. Off by default (README rally check 2027-01-02, not yet scored on the tuning matches).
SERVE_BACK = 6
TRAIL_LAST = False   # the rally's final hit has no usable flight after it (e.g. a hit called on a shuttle already on the floor): refit the
                     # previous flight as the rally's last shot (fit_last: stops in the net or on the floor) and drop that hit when this
                     # fits the track better than the mid-rally fit toward it. Off by default (same check as SERVE_Z).
JOINT = True   # refit the rally jointly with shared contacts (physics.fit_joint)   # last flight: cut the track where the shuttle stops moving   # CHAIN: next flight starts at this flight's fitted end (shared contact point)

def mb_contact(cam, J, J2, uv, feet_xy, hscale):
    """3D contact prior from lifted joints. J: (17,3) H36M joints, camera axes (x right, y down, z away), root-relative,
    arbitrary scale; J2: (17,3) COCO 2D joints; uv: shuttle pixel at the hit; feet_xy: court metres. Returns a point on
    the shuttle's camera ray (so the pixel still fits), the one nearest the wrist + 0.55 m along the forearm."""
    W = (cam['R'].T @ (J * hscale).T).T                     # camera axes -> court axes, metres
    W = W - (W[3] + W[6]) / 2 + np.r_[feet_xy, 0.08]          # ankles at the feet
    wr = [(16, 15, 10), (13, 12, 9)]                          # (H36M wrist, elbow, COCO wrist): right, left
    d = [np.hypot(*(J2[c, :2] - uv)) if J2[c, 2] > 0.3 else 1e9 for _, _, c in wr]
    w_, e_, _ = wr[int(np.argmin(d))]; f = W[w_] - W[e_]; c = W[w_] + 0.55 * f / max(np.linalg.norm(f), 1e-6)
    C = cam['C']; r = camera.ray(cam, uv); return C + max(0.0, (c - C) @ r) * r
def build(match, S, rallies=None, pose_stride=1):
    W = f'{framefeat.WORK}/{match}'; H = np.load(f'{W}/H.npy'); cam = camera.calibrate(H)
    F = framefeat.load(match); Pz = np.load(f'{W}/pose.npz'); kp, feet = Pz['kp'], Pz['feet']; PBOX = Pz['box']
    fps = float(open(f'{W}/fps.txt').read().split()[0]); dt = 1 / fps
    sx, sy, vis = F.sx.values * framefeat.IMG_W, F.sy.values * framefeat.IMG_H, F.vis.values > 0
    raw = pd.read_csv(f'{W}/rallies_ball.csv').set_index('Frame').reindex(range(len(F)))
    rvis = raw.Visibility.fillna(0).values > 0; rx, ry = raw.X.values, raw.Y.values
    idx_of = pd.Series(np.arange(len(F)), index=F.src_frame.values)
    J3 = np.load(f'{MB3D}/{match}_mb3d.npz')['j3d'].astype(float) if MB3D and os.path.exists(f'{MB3D}/{match}_mb3d.npz') else None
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
        def ground_m(i, side):
            if GROUND_WIN is None or side != 'near': return feet_m(i, side)
            ks = seg_idx[np.abs(seg_idx - i) <= GROUND_WIN]; Y = np.array([c2m(*feet[k, 0])[1] for k in ks])
            return feet_m(int(ks[np.nanargmax(Y)]), side) if np.isfinite(Y).any() else feet_m(i, side)
        def hit_m(i, side):
            fm_ = feet_m(i, side)
            if not FRONT_FOOT: return fm_
            a = kp[i, 0 if side == 'near' else 1, 15:17]
            if (a[:, 2] < 0.3).any(): return fm_
            az = ANKLE_Z if np.isscalar(ANKLE_Z) else ANKLE_Z[0 if side == 'near' else 1]
            if ANKLE_PX is not None:
                sl_ = 0 if side == 'near' else 1; bh = PBOX[i, sl_, 3] - PBOX[i, sl_, 1]
                if np.isfinite(bh): a = a.copy(); a[:, 1] += ANKLE_PX[sl_] * bh
            if az > 0: g = np.array([camera.floor_at(cam, a[j, :2], az) for j in range(2)])
            else: q = (H @ np.c_[a[:, :2], np.ones(2)].T).T; g = np.array(c2m(q[:, 0] / q[:, 2], q[:, 1] / q[:, 2])).T
            j = np.argmin(np.abs(g[:, 1] - 6.7)); ok = np.linalg.norm(g[j] - fm_) < 1.5 and (g[j, 1] - 6.7) * (fm_[1] - 6.7) > 0 and abs(g[j, 1] - 6.7) > 0.3
            return g[j] if ok else fm_
        def reach_pt(uv, f):
            p = physics.plane_point(cam, uv, f)
            if REACH is None or not np.isfinite(p).all(): return p
            s = REACH[0] * np.clip(1 - p[2] / REACH[1], 0, 1)
            return physics.plane_point(cam, uv, np.r_[f[0], f[1] + s * np.sign(6.7 - f[1])]) if s > 0 else p
        flights = []; prev_end = None; segs = []
        for k, i0 in enumerate(hits):
            land_m = None; uv_all = None
            i1 = hits[k + 1] if k + 1 < len(hits) else None
            end = i1 if i1 is not None else min(seg_idx[-1], i0 + int(3 * fps))
            if end - i0 < 3: continue
            uv = np.c_[rx[i0:end + 1], ry[i0:end + 1]]; v = rvis[i0:end + 1].copy()
            # drop isolated jumps (tracker switching to another bright object)
            jump = np.r_[False, np.linalg.norm(np.diff(uv, axis=0), axis=1) > 90] & v & np.r_[False, v[:-1]]
            v &= ~jump
            if i1 is None:  # last flight: keep the track up to the first long gap
                uv_all, v_all = uv.copy(), v.copy()
                gap = np.where(~v)[0]; gap = gap[gap > 3]
                if BRIDGE:   # cut only at a gap longer than BRIDGE frames
                    vi_ = np.where(v)[0]; d_ = np.diff(vi_); big = np.where(d_ > BRIDGE)[0]
                    if len(big) and vi_[big[0]] > 3: cut = vi_[big[0]] + 1; uv, v = uv[:cut], v[:cut]
                elif len(gap) > 2: cut = gap[2]; uv, v = uv[:cut], v[:cut]
                if LAST_V2:   # track up to the first gap longer than 10 frames (the model below handles net and floor), at most 2.5 s
                    uv, v = uv_all, v_all; vi_ = np.where(v)[0]; d_ = np.diff(vi_); big = np.where(d_ > 10)[0]
                    cut = vi_[big[0]] + 1 if len(big) else len(uv); cut = min(cut, int(2.5 * fps)); uv, v = uv[:cut], v[:cut]
                elif LAST_CUT:   # ...and stop where the shuttle comes to rest (landed / picked up): the track after that is not flight
                    vi = np.where(v)[0]; stop = len(uv)
                    for a_, b_ in zip(vi[3:], vi[:-3]):
                        if a_ > 6 and np.linalg.norm(uv[a_] - uv[b_]) < 3 * (a_ - b_) / 3 + 2: stop = a_; break
                    rest = stop < len(uv); stop = min(stop, int(1.6 * fps)); uv, v = uv[:stop], v[:stop]
                    if rest and v[-1]:   # resting pixel is on the floor: its court point (z=0) pins the flight's depth
                        q = H @ np.r_[uv[-1], 1.0]; land_m = np.r_[c2m(q[0] / q[2], q[1] / q[2]), 0.0]
            fh = hit_m(i0, sides[k]); p_hit = reach_pt((sx[i0], sy[i0]), fh) if np.isfinite(sx[i0]) else np.r_[fh, 1.5]
            if HIGH_FOOT is not None and np.isfinite(sx[i0]) and p_hit[2] > HIGH_FOOT: p_hit = physics.plane_point(cam, (sx[i0], sy[i0]), ground_m(i0, sides[k]))
            p_hit[2] = np.clip(p_hit[2], 0.05, 3.5)
            if J3 is not None and np.isfinite(sx[i0]):
                sl = 0 if sides[k] == 'near' else 1; Jr = J3[seg_idx, sl]; ok_ = np.abs(Jr).sum((1, 2)) > 0
                if ok_.any() and np.abs(J3[i0, sl]).sum() > 0:
                    hgt = np.median(np.linalg.norm(Jr[ok_, 10] - (Jr[ok_, 3] + Jr[ok_, 6]) / 2, axis=1))
                    q = mb_contact(cam, J3[i0, sl], kp[i0, sl], np.r_[sx[i0], sy[i0]], hit_m(i0, sides[k]), 1.65 / max(hgt, 1e-6))
                    if np.isfinite(q).all() and (q[1] - 6.7) * (p_hit[1] - 6.7) > 0 and 0.05 < q[2] < 3.5: p_hit = q
            chained = CHAIN and prev_end is not None and prev_end[0] == i0
            if chained: p_hit = prev_end[1].copy(); p_hit[2] = np.clip(p_hit[2], 0.06, 3.7)
            p_end = None
            if i1 is not None:
                fr = hit_m(i1, sides[k + 1]); p_end = reach_pt((sx[i1], sy[i1]), fr) if np.isfinite(sx[i1]) else np.r_[fr, 1.5]
                if HIGH_FOOT is not None and np.isfinite(sx[i1]) and p_end[2] > HIGH_FOOT: p_end = physics.plane_point(cam, (sx[i1], sy[i1]), ground_m(i1, sides[k + 1]))
                p_end[2] = np.clip(p_end[2], 0.05, 3.5)
            if p_end is None and land_m is not None and np.all(np.abs(land_m[:2] - [3.05, 6.7]) < [5, 9]): p_end = land_m
            if v.sum() < 3: continue
            if p_end is not None and not np.isfinite(p_end).all(): p_end = None
            if not np.isfinite(p_hit).all():   # no usable start point (e.g. no feet and no shuttle pixel at the hit): skip this flight
                print('rally3d: skipped flight, start point not finite', match, s, r, k, p_hit, flush=True); prev_end = None; continue
            zb = {}
            if SERVE_Z is not None and k == 0 and i1 is not None and not chained and p_hit[2] > SERVE_Z + 0.3:
                best_ = None; zb = dict(zlo=SERVE_Z - 0.5, zhi=SERVE_Z + 0.2)
                for b_ in range(0, SERVE_BACK + 1):
                    if i0 - b_ < seg_idx[0]: break
                    ph = p_hit.copy(); ph[2] = SERVE_Z
                    uvb = np.r_[np.zeros((b_, 2)), np.nan_to_num(uv)]; vb = np.r_[np.zeros(b_, bool), v]
                    ftb = physics.fit(cam, uvb, vb, dt, ph, p_end, w_end=W_END)
                    if os.environ.get('RC_DEBUG'): print('serve shift', b_, round(ftb['rms_px'], 2), np.round(ftb['p0'], 2), flush=True)
                    if ftb['p0'][2] <= SERVE_Z + 0.1: best_ = (ftb['rms_px'], b_, ph, uvb, vb); break   # latest start consistent with a legal serve height
                if best_ is not None:
                    _, b_, p_hit, uv, v = best_; i0 = i0 - b_; hits[k] = i0
                else: zb = {}
            if LAST_V2 and i1 is None:
                ft = physics.fit_last(cam, uv, v, dt, p_hit)
                if ft['S'][-1] < 2:   # track ends in the air: carry on by the same model until it is at rest (at most 2.5 s more)
                    Pe, Se = physics.simulate_end(ft['p0'], ft['v0'], len(uv) + int(2.5 * fps), dt); r_ = np.where(Se == 2)[0]
                    ft = dict(ft, P=Pe[:r_[0] + 1] if len(r_) else Pe)
                else: ft = dict(ft, P=ft['P'][:int(np.where(ft['S'] == 2)[0][0]) + 1])
            else:
                wr = WRIST(match, int(i0), sides[k]) if WRIST is not None else None
                ft = physics.fit(cam, uv, v, dt, p_hit, p_end, w_end=W_END, fix_start=chained, wrist=wr)
            P = ft['P']; prev_end = (end, P[-1].copy()) if i1 is not None else None
            if i1 is None and FEW and v.sum() < FEW:   # too little track to extrapolate a landing
                P = P[:int(np.where(v)[0][-1]) + 1]
            if i1 is None:  # last flight: stop where it reaches the floor
                below = np.where(P[:, 2] <= 0)[0]
                if len(below): P = P[:below[0] + 1]; P[-1, 2] = 0
            segs.append(dict(side=sides[k], uv=uv.astype(float), vis=v, p_hit=p_hit, wp=HIGH_W if p_hit[2] > (HIGH_FOOT or 1.8) else 1.0, p_end=p_end, p0=ft['p0'], v0=ft['v0'], i0=int(i0), end=end, last=i1 is None, wrist=WRIST(match, int(i0), sides[k]) if WRIST is not None else None, **zb))
            flights.append(dict(i0=int(i0), n=len(P), P=P.round(3).tolist(), rms_px=ft['rms_px'], speed0=ft['speed0'], side=sides[k]))
            checks.append(dict(match=match, set=s, rally=r, k=k, rms_px=ft['rms_px'], med_px=ft['med_px'], speed0=ft['speed0'],
                               z0=float(ft['p0'][2]), last=i1 is None, land_x=float(P[-1, 0]), land_y=float(P[-1, 1])))
        if TRAIL_LAST and segs and not segs[-1]['last'] and segs[-1]['i0'] != hits[-1]:
            sg = segs[-1]; i0 = sg['i0']; endl = min(seg_idx[-1], i0 + int(3 * fps))
            uvl = np.c_[rx[i0:endl + 1], ry[i0:endl + 1]]; vl = rvis[i0:endl + 1].copy()
            vl &= ~(np.r_[False, np.linalg.norm(np.diff(uvl, axis=0), axis=1) > 90] & vl & np.r_[False, vl[:-1]])
            vi_ = np.where(vl)[0]; big = np.where(np.diff(vi_) > 10)[0]
            cut = min(vi_[big[0]] + 1 if len(big) else len(uvl), int(2.5 * fps)); uvl, vl = uvl[:cut], vl[:cut]
            if vl.sum() >= 3:
                ft = physics.fit_last(cam, uvl, vl, dt, sg['p_hit'])
                if ft['rms_px'] < flights[-1]['rms_px']:
                    if ft['S'][-1] < 2:
                        Pe, Se = physics.simulate_end(ft['p0'], ft['v0'], len(uvl) + int(2.5 * fps), dt); r_ = np.where(Se == 2)[0]; P = Pe[:r_[0] + 1] if len(r_) else Pe
                    else: P = ft['P'][:int(np.where(ft['S'] == 2)[0][0]) + 1]
                    below = np.where(P[:, 2] <= 0)[0]
                    if len(below): P = P[:below[0] + 1]; P[-1, 2] = 0
                    segs[-1] = dict(sg, uv=uvl.astype(float), vis=vl, p_end=None, p0=ft['p0'], v0=ft['v0'], end=endl, last=True)
                    flights[-1] = dict(flights[-1], n=len(P), P=P.round(3).tolist(), rms_px=ft['rms_px'], speed0=ft['speed0'])
                    checks[-1] = dict(checks[-1], rms_px=ft['rms_px'], med_px=ft['med_px'], speed0=ft['speed0'], z0=float(ft['p0'][2]), last=True, land_x=float(P[-1, 0]), land_y=float(P[-1, 1]))
                    hits = [h for h in hits if h <= i0]
        if JOINT and len(segs) > 1:
            for a_, b_ in zip(segs[:-1], segs[1:]): a_['joins'] = a_['end'] == b_['i0']; a_['answered'] = a_['joins'] and a_['side'] != b_['side']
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
