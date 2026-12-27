"""Hitter's 3D wrists at hit frames from SAM 3D Body outputs (<dir>/<match>_sam3d.pkl: res list of dict(i, slot, kp3, cam_t)),
placed in court metres with the match camera. Near bodies: scaled along the camera rays so the lower ankle is at z=0.08.
Far bodies: scaled about the camera centre so the ankle midpoint lands on the 2D feet point (pose.npz 'feet'): the ankle-height
placement put far bodies ~0.4 m too deep (2026-12-27, vs ShuttleSet player locations). Bodies off court / on the wrong side are dropped.
wrists(match, cam, feet) -> {(frame row i, slot): (2,3) array [right wrist, left wrist]}."""
import os, pickle, numpy as np
DIR = os.environ.get('RC_BODIES')   # directory of <match>_sam3d.pkl, or None
LA, RA, LW, RW = 13, 14, 62, 41
U = 300 / 6.1
_cache = {}
def wrists(m, cam, feet):
    if m in _cache: return _cache[m]
    out = {}; p = f'{DIR}/{m}_sam3d.pkl' if DIR else None
    if p and os.path.exists(p):
        Rm = np.asarray(cam['R'], float); C = np.asarray(cam['C'], float)
        for r in pickle.load(open(p, 'rb'))['res']:
            V = (Rm.T @ (np.asarray(r['kp3'], float) + np.asarray(r['cam_t'], float)).T).T; sl = int(r['slot']); i = int(r['i'])
            if sl == 1 and i < len(feet) and np.isfinite(feet[i, 1]).all():
                f = np.array([(feet[i, 1, 0] - 25) / U, (feet[i, 1, 1] - 150) / U]); Va = (V[LA] + V[RA]) / 2
                k = ((f - C[:2]) @ Va[:2]) / (Va[:2] @ Va[:2]); W = C + k * V
            else:
                a = min((LA, RA), key=lambda j: V[j, 2]); W = C + ((0.08 - C[2]) / V[a, 2]) * V
            ft = (W[LA, :2] + W[RA, :2]) / 2
            if not (-1.5 < ft[0] < 7.6 and -2 < ft[1] < 15.4 and (sl == 0) == (ft[1] > 6.7) and W[:, 2].max() < 2.6): continue
            out[(i, sl)] = W[[RW, LW]]
    _cache[m] = out; return out
