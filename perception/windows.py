"""Rally windows: the eval protocol scores strokes inside gold rally windows (first hit - PRE s .. last hit + POST s),
the same unit ShuttleSet and the CoachAI challenge use. Only the window bounds come from gold; nothing inside does.
cut(): one frame-accurate ffmpeg pass writes all windows of a match into one video + a frame map."""
import os, subprocess, numpy as np, pandas as pd
PRE, POST = 2.0, 2.0

def windows(gold, fps, n_frames=None):
    w = []
    for (s, r), g in gold.groupby(['set', 'rally']):
        a = int(g.frame_num.min() - PRE * fps); b = int(g.frame_num.max() + POST * fps)
        a = max(a, 0); b = min(b, n_frames - 1) if n_frames else b
        w.append((int(s), int(r), a, b))
    return pd.DataFrame(w, columns=['set', 'rally', 'f0', 'f1']).sort_values('f0').reset_index(drop=True)

def cut(video, W, out_mp4, out_map, crf=20):
    """Writes the union of windows as one clip. out_map: row i = source frame of output frame i, plus set/rally."""
    expr = '+'.join(f'between(n,{a},{b})' for a, b in zip(W.f0, W.f1))
    fm = []
    for r in W.itertuples(): fm += [(f, r.set, r.rally) for f in range(r.f0, r.f1 + 1)]
    fm = pd.DataFrame(fm, columns=['src_frame', 'set', 'rally']).drop_duplicates('src_frame').sort_values('src_frame')
    script = out_mp4 + '.filter'
    open(script, 'w').write(f"select='{expr}'")
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-filter_script:v', script, '-fps_mode', 'passthrough',
                    '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf), out_mp4], check=True)
    os.remove(script)
    fm.reset_index(drop=True).to_csv(out_map, index_label='frame')
    return fm
