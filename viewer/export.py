"""Perception's rally files -> the files viewer/index.html plays.

python viewer/export.py <in_dir> <titles.json> <site_dir> [before_dir]
in_dir holds <name>.json + <name>.mp4 per rally; titles.json maps group -> {name: title or
[title, note]}, in menu order. before_dir holds an earlier fit of the same rallies as <name>.json: the page then switches
between the two. ShuttleSet marks landings in image pixels, so its landings in metres move with the court fit; both versions
are measured against the landings on <in_dir>'s court.

Input JSON (metres: x across from the camera's left sideline, y from the far baseline to the near one, z up; every frame
index counts from the rally's first frame, which is clip frame 0): match, set, rally, fps, n_frames, camera{K,R,t},
flights[{hit_frame, side, hitter, type_pred, rms_px, P}], shuttleset[{hit_frame, shot, player, landing}],
frames[{shuttle_px [u, v, visible], players [near, far] or null (camera cut), each {feet, kp: 17 COCO joints or null}}].
Pose is stood upright from 2D joints ('flat'); a 3D pose model fills the same `kp` and sets "pose_kind": "3d".
A player may also have racket {grip, head (middle of the strings), seen (true only where a racket model found it on the video), pinned (turned to the shuttle), normal (optional)} and
toes [left, right].

The page also needs three.min.js and OrbitControls.js from three@0.128.0 beside it. Clips are broadcast footage: they stay
out of this repository."""
import json, math, os, shutil, statistics, sys

SS_WINDOW = 8   # a ShuttleSet shot belongs to a detected hit within this many frames


def match_shots(flights, labels):
    """Same player first, then either (a hit given to the wrong player); closest pairs first. {flight index: label index}."""
    pairs = sorted((f['hitter'] != s['player'], abs(f['hit_frame'] - s['hit_frame']), i, j)
                   for i, f in enumerate(flights) for j, s in enumerate(labels))
    out = {}
    for _, d, i, j in pairs:
        if d <= SS_WINDOW and i not in out and j not in out.values():
            out[i] = j
    return out


def player(p):
    out = dict(feet=p['feet'], j=p['kp'])
    if p.get('racket'):
        out['r'] = p['racket']
    if p.get('toes'):
        out['t'] = p['toes']
    return out


def blend(a, b, w):
    if isinstance(a, dict):
        return {k: blend(a[k], b[k], w) for k in a if k in b}
    if isinstance(a, list):
        return [blend(x, y, w) for x, y in zip(a, b)]
    if isinstance(a, (bool, str)):
        return a if a == b else False
    return a + (b - a) * w


def fill_gaps(track, longest=3):
    """A 3D body missing for a few frames moves evenly between its neighbours, so that it does not blink. Its racket is an estimate."""
    out, seen = list(track), [i for i, p in enumerate(track) if p]
    for a, b in zip(seen, seen[1:]):
        if b - a - 1 <= longest:
            for i in range(a + 1, b):
                out[i] = blend(track[a], track[b], (i - a) / (b - a))
                if 'r' in out[i]:
                    out[i]['r'].update(seen=False, source='filled')
    return out


def convert(J, title, clip):
    L = [s for s in J['shuttleset'] if s['shot'] != 'unknown' or s['landing']]   # unlabelled shots carry no usable time or landing
    m = match_shots(J['flights'], L)
    ss = lambda s: dict(frame=s['hit_frame'], type=s['shot'], hitter=s['player'], land=s['landing'])
    pose = {side: [fr['players'] and fr['players'][k] and player(fr['players'][k]) for fr in J['frames']]
            for k, side in enumerate(('near', 'far'))}
    if J.get('pose_kind') == '3d':
        pose = {side: fill_gaps(track) for side, track in pose.items()}
    return dict(match=J['match'], title=title, set=J['set'], rally=J['rally'], fps=J['fps'], n=J['n_frames'], clip=clip,
                cam={k: J['camera'][k] for k in 'KRt'}, pose_kind=J.get('pose_kind', 'flat'), pose=pose,
                track=[fr['shuttle_px'][:2] if fr['shuttle_px'][2] else None for fr in J['frames']],
                flights=[dict(f=f['hit_frame'], side=f['side'], hitter=f['hitter'], type=f['type_pred'], rms=f['rms_px'],
                              P=f['P'], ss=ss(L[m[i]]) if i in m else None) for i, f in enumerate(J['flights'])],
                unlabelled=len(J['shuttleset']) - len(L),
                missed=[ss(s) for j, s in enumerate(L) if j not in m.values()])


def median_error(out):
    """Median metres from ShuttleSet's landings, over the shots that have one."""
    return round(statistics.median(math.dist(f['P'][-1][:2], f['ss']['land']) for f in out['flights'] if f['ss'] and f['ss']['land']), 2)


if __name__ == '__main__':
    src, titles, site = sys.argv[1:4]
    before = sys.argv[4] if len(sys.argv) > 4 else None
    for d in ('data', 'clips'):
        os.makedirs(f'{site}/{d}', exist_ok=True)
    index = []
    for group, name, title in ((g, n, t) for g, d in json.load(open(titles)).items() for n, t in d.items()):
        title, note = title if isinstance(title, list) else (title, '')
        J = json.load(open(f'{src}/{name}.json'))
        out = convert(J, title, f'clips/{name}.mp4')
        json.dump(out, open(f'{site}/data/{name}.json', 'w'), separators=(',', ':'))
        shutil.copyfile(f'{src}/{name}.mp4', f'{site}/clips/{name}.mp4')
        index.append(dict(group=group, title=title, note=note, data=f'data/{name}.json', error=median_error(out)))
        if before and os.path.exists(f'{before}/{name}.json'):
            old = convert({**json.load(open(f'{before}/{name}.json')), 'shuttleset': J['shuttleset']}, title, f'clips/{name}.mp4')
            json.dump(old, open(f'{site}/data/{name}.before.json', 'w'), separators=(',', ':'))
            index[-1].update(before=f'data/{name}.before.json', before_error=median_error(old))
        print(title, '|', len(out['flights']), 'shots,', sum(f['ss'] is None for f in out['flights']), 'not in ShuttleSet,', len(out['missed']), 'missed')
    json.dump(index, open(f'{site}/rallies.json', 'w'), indent=1)
