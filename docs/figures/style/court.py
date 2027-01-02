"""Pictures of one real rally (rally.json) for kit.py figures: video frames, the 3D court, players, rackets, shuttle.

Blue = Chou, red = Momota, yellow = shuttle. Rackets are sketched along the forearm, because they aren't tracked yet.
"""
import json
import math
import os

import numpy as np

RALLY = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rally.json")))
FLIGHTS, FRAMES = RALLY["flights"], RALLY["frames"]
HITS = [f["hit"] for f in FLIGHTS]
COLOR = {"Chou": "blue", "Momota": "red"}
W, L, NET = 6.1, 13.4, 6.7
LINES = [((0, 0), (W, 0)), ((0, L), (W, L)), ((0, 0), (0, L)), ((W, 0), (W, L)), ((.46, 0), (.46, L)), ((W - .46, 0), (W - .46, L)),
         ((0, .76), (W, .76)), ((0, L - .76), (W, L - .76)), ((0, 4.72), (W, 4.72)), ((0, 8.68), (W, 8.68)), ((W / 2, 0), (W / 2, 4.72)), ((W / 2, 8.68), (W / 2, L))]
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
ARM = {"blue": (8, 10), "red": (7, 9)}                            # elbow and wrist: Chou right-handed, Momota left-handed
K, R, T = (np.array(RALLY["camera"][k]) for k in "KRt")


def camera(p):
    """Court metres to pixels of the 1280 x 720 broadcast frame."""
    q = K @ (R @ np.array(p, float) + T)
    return q[0] / q[2], q[1] / q[2]


def look(eye, at, zoom, cx, cy):
    """A camera at eye looking at the point at, which lands on (cx, cy)."""
    eye, at = np.array(eye, float), np.array(at, float)
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return lambda p: (cx - zoom * ((np.array(p) - eye) @ x) / ((np.array(p) - eye) @ z), cy + zoom * ((np.array(p) - eye) @ y) / ((np.array(p) - eye) @ z))


def court(f, view):
    for c, a, b in (("surround", 1.5, 1.9), ("floor", 0, 0)):
        f.line([view((x, y, 0)) for x, y in ((-a, -b), (W + a, -b), (W + a, L + b), (-a, L + b))], c, 0, fill=c, close=True)
    for a, b in LINES:
        f.line([view((*a, 0)), view((*b, 0))], "white", 1.2)


def net(f, view):
    f.line([view(p) for p in ((0, NET, .76), (W, NET, .76), (W, NET, 1.524), (0, NET, 1.55))], "white", .5, fill="white", close=True, fillopacity=.33)
    for k in range(1, 20):
        f.line([view((W * k / 20, NET, .76)), view((W * k / 20, NET, 1.53))], "white", .5, opacity=.7)
    for z in (.95, 1.14, 1.33):
        f.line([view((0, NET, z)), view((W, NET, z))], "white", .5, opacity=.7)
    f.line([view((0, NET, 1.55)), view((W / 2, NET, 1.524)), view((W, NET, 1.55))], "white", 2.4)
    for x in (0, W):
        f.line([view((x, NET, 0)), view((x, NET, 1.55))], "post", 2.4)


def player(f, person, view, color, size):
    """A stick figure with white joints."""
    j = [view(p) if p else None for p in person["joints"]]
    for c, width, opacity in (("white", size * 1.55, .8), (color, size, 1)):
        for a, b in LIMBS:
            if j[a] and j[b]:
                f.line([j[a], j[b]], c, width, opacity=opacity)
    face = [p for p in j[:5] if p]
    x, y = np.mean(face if face else [j[5], j[6]], 0)
    f.dot(x, y - size * .5, size * 1.35, color, "white", size * .28)
    for p in j[5:]:
        if p:
            f.dot(*p, size * .42, "white")


def racket(f, person, view, color, scale=1, planned=False):
    """Sketched along the forearm, 1.15 m long so that it can be seen. planned = see-through gray, dashed when large: no model uses it yet."""
    a, b = (np.array(person["joints"][i], float) for i in ARM[color])
    hand, tip = np.array(view(b)), np.array(view(b + 1.15 * (b - a) / np.linalg.norm(b - a)))
    d, turn = np.linalg.norm(tip - hand), math.degrees(math.atan2(*(tip - hand)[::-1]))
    if planned:
        q = scale ** .5
        look = f'stroke-dasharray="{3.2 * q:.1f} {2.2 * q:.1f}"' if scale > 1.3 else 'opacity=".6"'      # dashes don't read on a small racket
        f.raw(f'<g transform="translate({hand[0]:.1f} {hand[1]:.1f}) rotate({turn:.1f})" fill="none" stroke="@planned" stroke-width="{1.9 * q:.1f}" {look}>'
              f'<path d="M0 0H{d * .57:.1f}"/><ellipse cx="{d * .79:.1f}" rx="{d * .215:.1f}" ry="{d * .165:.1f}"/></g>')
        return
    f.raw(f'<g transform="translate({hand[0]:.1f} {hand[1]:.1f}) rotate({turn:.1f})" fill="none" stroke-linecap="round">')
    for c, width in (("black", 3.4 * scale), ("white", 1.9 * scale)):
        fill = ' fill="@white" fill-opacity=".25"' if c == "white" else ""
        f.raw(f'<path d="M{-d * .06:.1f} 0H{d * .57:.1f}" stroke="@{c}" stroke-width="{width:.1f}"/><ellipse cx="{d * .79:.1f}" rx="{d * .215:.1f}" ry="{d * .165:.1f}" stroke="@{c}" stroke-width="{width:.1f}"{fill}/>')
    strings = "".join(f"M{d * .61:.1f} {q * d * .165:.1f}H{d * .97:.1f}M{d * (.79 + q * .215):.1f} {-d * .14:.1f}V{d * .14:.1f}" for q in (-.5, 0, .5))
    f.raw(f'<path d="{strings}" stroke="@white" stroke-width=".6"/></g>')


def hit(f, x, y, i, r=8.5):
    """Hit i of the rally: a numbered dot in the hitter's color."""
    f.dot(x, y, r, COLOR[FLIGHTS[i]["by"]], "white", 1.3)
    f.text(x, y + r * .54, str(i + 1), r * 1.5, bold=True, color="white")


def timeline(f, x0, x1, y, count, end, r=8.5):
    """Who hit and when: the first count hits on a line that stops at frame end."""
    f.line([(x0, y), (x1, y)])
    for i in range(count):
        hit(f, x0 + r + (x1 - x0 - r) * (HITS[i] - HITS[0]) / (end - HITS[0]), y, i, r)


def shuttle(f, x, y, r=5):
    f.dot(x, y, r, "shuttle", "white", r * .3)


def tracked(f, x, y, r=3.2):
    """One tracked shuttle position."""
    f.dot(x, y, r, "shuttle", "shuttleedge", .7)


def video(f, x, y, w, h, frame, area=(330, 95, 640, 500)):
    """A broadcast frame redrawn from the tracks. Never use the real frame: the repository is public."""
    k = max(w / area[2], h / area[3])
    left = area[0] + (area[2] - w / k) / 2
    place = lambda p: (x + (p[0] - left) * k, y + (p[1] - area[1]) * k)
    view = lambda p: place(camera(p))
    near, far = FRAMES[frame]["players"]
    f.picture(x, y, w, h)
    court(f, view)
    player(f, far, view, "red", 2.6)
    racket(f, far, view, "red", .7)
    net(f, view)
    player(f, near, view, "blue", 3.6)
    racket(f, near, view, "blue", .8)
    u, v, seen = FRAMES[frame]["shuttle"]
    if seen:
        shuttle(f, *place((u, v)), 4)
    f.end_picture()


def scene(f, x, y, w, h, frame, flights, whole=False, eye=(22, 20, 11), at=(3.05, 6.7, .8), extra=None, room=(), hits=None, paths=True):
    """The 3D rally at a frame, from a raised side corner, sized so that the whole court and every flight fit.

    flights = how many to draw; whole = also the part after the frame. extra(view) draws more, room = 3D points it needs.
    hits = number every hit so far in the hitter's color; {i: (dx, dy)} moves a number off a player, {} moves none.
    paths=False leaves the rally so far out, for a picture of what comes next.
    """
    k = min(w / 284, h / 262)
    flat = look(eye, at, 1000, 0, 0)
    seen = [flat(p) for p in [(a, b, 0) for a in (-.4, W + .4) for b in (-.4, L + .4)] + [p for q in FLIGHTS[:flights] for p in q["path"]] + list(room)]
    low, high = np.min(seen, 0), np.max(seen, 0)
    size = min((w - 12) / (high[0] - low[0]), (h - 28) / (high[1] - low[1]))
    middle = (low + high) / 2 * size
    view = look(eye, at, 1000 * size, x + w / 2 - middle[0], y + h / 2 - middle[1])
    near, far = FRAMES[frame]["players"]
    f.picture(x, y, w, h)
    court(f, view)
    player(f, far, view, "red", 3.2 * k)
    racket(f, far, view, "red", .95 * k, planned=True)
    net(f, view)
    now = max(i for i, q in enumerate(FLIGHTS[:flights]) if q["hit"] <= frame)
    shown = [(i, q, q["path"] if whole else q["path"][:max(frame - q["hit"] + 1, 0)]) for i, q in enumerate(FLIGHTS[:flights])]
    shown = [s for s in shown if len(s[2]) > 1]
    age = lambda i: 1 if whole and abs(i - now + .5) < 1 else max(.45, 1 - .2 * abs(now - i))      # older flights fade
    drawn = shown if paths else []
    for i, q, path in drawn:                                      # shadows on the floor show how high the shuttle is
        f.line([view((a, b, 0)) for a, b, _ in path], "black", 2 * max(k, .8), opacity=.3 * age(i))
    for i, q, path in drawn:
        f.line([view(p) for p in path], "shuttle", (3 if i == now else 2) * max(k, .8), opacity=age(i))
    ball = next(path[0] if whole else path[-1] for i, q, path in shown if i == now)
    f.line([view(ball), view((ball[0], ball[1], 0))], "white", 1.2, opacity=.8)
    if extra:
        extra(view)
    if hits is not None:
        for i, q, path in shown:
            hit(f, *np.add(view(path[0]), hits.get(i, (0, 0))), i, 7.5)
    if extra or hits is not None:                                 # again, so that nothing hides the player
        player(f, far, view, "red", 3.2 * k)
        racket(f, far, view, "red", .95 * k, planned=True)
    player(f, near, view, "blue", 4 * k)
    racket(f, near, view, "blue", 1.1 * k, planned=True)
    shuttle(f, *view(ball), 5.5 * max(k, .8))
    f.end_picture()


WHO = (("blue", "Chou"), ("red", "Momota"), ("yellow", "Shuttle"), (None, "Racket, planned"))
