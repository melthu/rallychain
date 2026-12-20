"""Map each dev match to a YouTube URL (ShuttleSet links + BWF TV uploads found Dec 14)."""
import pandas as pd
from rallychain.data import norm_name

VID = "/mnt/project-files/rallychain-video/"


def video_urls(d):
    out = {}
    v = pd.read_csv(VID + "dev_video_list.csv")
    for _, r in v.dropna(subset=["url"]).iterrows():
        out[norm_name(r.video)] = (r.url, float(r.labels_fps))
    u = pd.read_csv(VID + "unlinked_matches_youtube.csv")
    u = u[(u.split == "dev") & (u.confidence == "high")]
    folds = pd.read_csv("splits/cv_folds.csv").set_index("match").date
    meta = d.groupby("match")[["name_A", "name_B"]].first()
    for _, r in u.iterrows():
        for m, (a, b) in meta.iterrows():
            if m in out or folds.get(m) != r.date:
                continue
            if {norm_name(a), norm_name(b)} == {norm_name(r.winner), norm_name(r.loser)}:
                out[m] = (r.url, float(r.labels_fps))
    return out


def match_titles(d):
    """Readable 'Winner vs Loser · Tournament Round' per match key."""
    out = {}
    v = pd.read_csv(VID + "dev_video_list.csv")
    keyed = {norm_name(r.video): r for _, r in v.iterrows()}
    u = pd.read_csv(VID + "unlinked_matches_youtube.csv")
    meta = d.groupby("match")[["name_A", "name_B"]].first()
    for m, (a, b) in meta.iterrows():
        r = keyed.get(m)
        if r is None:
            hit = u[u.apply(lambda x: {norm_name(x.winner), norm_name(x.loser)} == {norm_name(a), norm_name(b)}, axis=1)]
            r = hit.iloc[0] if len(hit) == 1 else None
        out[m] = f"{a} vs {b}" + (f" · {_nice(r.tournament)} {r['round']}" if r is not None else "")
    return out


KEEP = {"BWF", "HSBC", "YONEX-SUNRISE"}


def _nice(t):
    """'HSBC BWF WORLD TOUR FINALS 2020' -> 'HSBC BWF World Tour Finals 2020'."""
    return " ".join(w if w in KEEP or not w.isupper() or not w.isalpha() else w.title() for w in str(t).split())
