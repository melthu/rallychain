"""Shared feature builder for the geometry -> shot-type classifier (ShuttleSet rows or video strokes).
Expects court-unit columns hit_x/y, landing_x/y, player_location_x/y, opponent_location_x/y, frame_num,
ball_round, hit_height, player(side or A/B) grouped in one rally."""
import numpy as np, pandas as pd
FEATURES = ['hit_mx', 'hit_my', 'landing_mx', 'landing_my', 'flight', 'prev_flight', 'player_location_mx',
            'player_location_my', 'opponent_location_mx', 'opponent_location_my', 'serve', 'hit_height',
            'dx', 'dy', 'dist', 'speed']

def featurize(s, fps_scale=1.0, rally_col=None):
    s = s.copy()
    g = s.groupby(rally_col) if rally_col else None
    nxt = g.frame_num.shift(-1) if g is not None else s.frame_num.shift(-1)
    prv = g.frame_num.shift(1) if g is not None else s.frame_num.shift(1)
    s['flight'] = (nxt - s.frame_num) * fps_scale; s['prev_flight'] = (s.frame_num - prv) * fps_scale
    s.loc[(s.ball_round > 1) & s.prev_flight.isna(), 'prev_flight'] = 26  # clip started mid-rally: typical gap
    far = s.player_location_y < 480
    for p in ['hit', 'landing', 'player_location', 'opponent_location']:
        s[p + '_mx'] = np.where(far, 350 - s[p + '_x'], s[p + '_x'])
        s[p + '_my'] = np.where(far, 960 - s[p + '_y'], s[p + '_y'])
    s['hit_mx'] = s.hit_mx.fillna(s.player_location_mx); s['hit_my'] = s.hit_my.fillna(s.player_location_my)
    s['serve'] = (s.ball_round == 1).astype(int); s['hit_height'] = s.hit_height.astype(float)
    s['dx'] = s.landing_mx - s.hit_mx; s['dy'] = s.landing_my - s.hit_my
    s['dist'] = np.hypot(s.dx, s.dy); s['speed'] = s.dist / s.flight.clip(lower=1)
    return s
