"""Fill WASB track gaps with stock TrackNet points that join the WASB track smoothly.
Seen by eye on tuning matches: WASB often loses the shuttle for 8-25 frames in front of the far player (white shirts, ad
boards), where TrackNet still has it. A stock point inside a WASB gap is kept only when it stays within JUMP px/frame
of the last kept point (WASB's before the gap, or an earlier kept stock point), and the filled run must also reach the
WASB point after the gap the same way; otherwise the gap is left empty (stock's billboard/phantom spots fail this)."""
import numpy as np, pandas as pd
JUMP, MAXGAP = 60, 40

def fuse(wb, st, main=None):
    """main: optional bool per frame, True on the main camera view; stock points are only used there (close-ups gave fake fills)."""
    n = min(len(wb), len(st)); out = wb.copy()
    v = out.Visibility.values[:n] > 0; x = out.X.values.astype(float); y = out.Y.values.astype(float)
    sv = st.Visibility.values[:n] > 0
    if main is not None: sv &= np.r_[main, np.zeros(max(0, n - len(main)), bool)][:n]
    sx = st.X.values.astype(float); sy = st.Y.values.astype(float)
    d = np.diff(np.r_[0, (~v).astype(int), 0]); S, E = np.where(d == 1)[0], np.where(d == -1)[0]; nf = 0
    for a, b in zip(S, E):
        if a == 0 or b >= n or b - a > MAXGAP: continue
        px, py, pk = x[a - 1], y[a - 1], a - 1; keep = []
        for k in range(a, b):
            if sv[k] and np.hypot(sx[k] - px, sy[k] - py) <= JUMP * (k - pk): keep.append(k); px, py, pk = sx[k], sy[k], k
        if keep and np.hypot(x[b] - px, y[b] - py) <= JUMP * (b - pk):
            out.loc[keep, 'X'] = sx[keep]; out.loc[keep, 'Y'] = sy[keep]; out.loc[keep, 'Visibility'] = 1; nf += len(keep)
    return out, nf
