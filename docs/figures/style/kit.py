"""Drawing kit for the README figures. The rules are in STYLE.md; next_shot.py and rally_reconstruction.py are the examples.

Draw once: colors are names from COLORS, and save() writes a light and a dark SVG.
"""
import math
import os
import re
from html import escape

COLORS = {  # name: (light mode, dark mode)
    "page": ("#ffffff", "#0d1117"), "ink": ("#1a1a1a", "#eeeeea"), "gray": ("#666666", "#a5a5a0"), "edge": ("#aab3c0", "#555c66"), "white": ("#ffffff", "#ffffff"),
    # panels
    "input": ("#eef4ef", "#1c2620"), "inputedge": ("#4f9f74", "#4f9f74"), "card": ("#ffffff", "#191919"), "group": ("#f2f0f7", "#232129"),
    "green": ("#eef4ef", "#1c2620"), "cream": ("#f6f3ec", "#24221c"), "bluepanel": ("#ecf0f8", "#1c212c"), "block": ("#f5f5f5", "#25292e"), "boxedge": ("#4a4f55", "#b9bec4"), "testing": ("#7a5af0", "#7a5af0"),
    # boxes: what a step is
    "network": ("#f9d8c6", "#5a3a28"), "learned": ("#fbeec1", "#51461f"), "feed": ("#cfe1f3", "#26405c"), "plain": ("#ffffff", "#191919"), "data": ("#e4e4e4", "#3a3a3a"),
    # data: who or what it is, and the faded version
    "blue": ("#2f6cb5", "#2f6cb5"), "red": ("#cf4f37", "#cf4f37"), "yellow": ("#e6a90a", "#e6a90a"),
    "bluefade": ("#c5d9f2", "#2b415e"), "redfade": ("#f6cbc2", "#8a4a42"), "yellowfade": ("#fdf0b8", "#77692a"),
    # pictures look the same in both modes
    "floor": ("#4f9f74", "#4f9f74"), "floorfade": ("#a9d3ba", "#a9d3ba"), "surround": ("#2f5e86", "#2f5e86"), "night": ("#27313b", "#27313b"), "black": ("#10141a", "#10141a"), "post": ("#39424c", "#39424c"), "planned": ("#d5d9de", "#d5d9de"),
    "shuttle": ("#ffc82e", "#ffc82e"), "shuttleedge": ("#7a5800", "#7a5800"), 
    
}
WIDTH = 1480
GAP = 30                                       # between columns, where the arrows go
TITLE, TEXT, NOTE = 23, 18, 16                 # the only text sizes: panel titles, names and boxes, gray notes under a name
ARROW = 1.7


def width(text, size, bold=False):
    """Rough width of a line of Helvetica."""
    narrow = sum(text.count(c) for c in "iljtfrI.,' ")
    return size * ((.63 if bold else .56) * (len(text) - narrow) + (.38 if bold else .31) * narrow)



class Fig:
    def __init__(self, name, alt, height):
        self.height = height
        self.name, self.alt, self.out, self.clips = name, alt, [], 0

    def raw(self, svg):
        self.out.append(svg)

    # --- marks
    def text(self, x, y, lines, size=TEXT, anchor="middle", bold=False, color="ink", leading=23):
        for i, t in enumerate([lines] if isinstance(lines, str) else lines):
            weight = ' font-weight="700"' if bold else ""
            self.raw(f'<text x="{x:.1f}" y="{y + i * leading:.1f}" font-size="{size}" text-anchor="{anchor}"{weight} fill="@{color}">{escape(t)}</text>')

    def note(self, x, y, lines, anchor="middle"):
        """Gray words under a name or a picture. Several things are separated by commas."""
        self.text(x, y, lines, NOTE, anchor, color="gray", leading=18)

    def rect(self, x, y, w, h, fill="none", stroke="none", width=1.6, radius=8, dash="", opacity=1):
        paint = lambda c: c if c == "none" else f"@{c}"
        extra = (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{opacity}"' if opacity != 1 else "")
        self.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" fill="{paint(fill)}" stroke="{paint(stroke)}" stroke-width="{width}"{extra}/>')

    def line(self, points, color="ink", width=1.6, dash="", opacity=1, fill="none", close=False, fillopacity=1):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + ("Z" if close else "")
        extra = (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{opacity}"' if opacity != 1 else "") + (f' fill-opacity="{fillopacity}"' if fillopacity != 1 else "")
        self.raw(f'<path d="{d}" fill="{fill if fill == "none" else "@" + fill}" stroke="@{color}" stroke-width="{width:.2f}" stroke-linejoin="round" stroke-linecap="round"{extra}/>')

    def dot(self, x, y, r=4, color="ink", edge="none", width=1.2):
        self.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="@{color}" stroke="{edge if edge == "none" else "@" + edge}" stroke-width="{width:.2f}"/>')

    def arrow(self, x0, x1, y):
        """Straight, horizontal, pointing right."""
        self.raw(f'<path d="M{x0:.1f} {y:.1f}H{x1 - 7:.1f}" stroke="@ink" stroke-width="{ARROW}"/><path d="M{x1:.1f} {y:.1f}l-11 -4.5v9Z" fill="@ink"/>')

    def time(self, x0, x1, y):
        self.text(x0, y + 6, "time", anchor="start")
        self.arrow(x0 + 42, x1, y)

    # --- panels and boxes
    def panel(self, x, y, w, h, tint, title="", note=""):
        """A big part of the system. tint: input (green outline), green, cream, blue, card (white) or testing (dashed purple)."""
        if tint in ("input", "testing"):
            self.rect(x, y, w, h, "input" if tint == "input" else "card", "inputedge" if tint == "input" else "testing", 1.6, 14, "8 6" if tint == "testing" else "")
        else:
            self.rect(x, y, w, h, tint, "edge" if tint == "card" else "none", 1.4, 14)
        if title:
            self.text(x + 18, y + 33, title, TITLE, "start", bold=True)
            self.text(x + 18, y + 60, note, anchor="start", color="gray")

    def box(self, x, y, w, h, title=(), sub=(), kind="network"):
        """A named step. kind: network (orange), feed (blue), learned (yellow) or plain (white, nothing to learn)."""
        title, sub = [[t] if isinstance(t, str) else list(t) for t in (title, sub)]
        self.rect(x, y, w, h, kind, "boxedge", 1.5, 6)
        top = y + h / 2 - (len(title) * 23 + len(sub) * 21) / 2 + 17.5
        self.text(x + w / 2, top, title, bold=True)
        self.text(x + w / 2, top + len(title) * 23 - 1, sub, leading=21)

    def tag(self, x, y, label="testing"):
        self.rect(x, y, 70, 23, "testing", radius=11.5)
        self.text(x + 35, y + 16.5, label, 15, bold=True, color="white")

    def down(self, x, y0, y1):
        self.raw(f'<path d="M{x:.1f} {y0:.1f}V{y1 - 6:.1f}" stroke="@ink" stroke-width="{ARROW}"/><path d="M{x:.1f} {y1:.1f}l-4 -9h8Z" fill="@ink"/>')

    def up(self, x, y0, y1):
        self.raw(f'<path d="M{x:.1f} {y0:.1f}V{y1 + 6:.1f}" stroke="@ink" stroke-width="{ARROW}"/><path d="M{x:.1f} {y1:.1f}l-4 9h8Z" fill="@ink"/>')

    def bend(self, points, head=True, r=9):
        """A line with right-angle turns and round corners, for paths that split or join. It must end going right if it has a head."""
        d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
        for a, b, c in zip(points, points[1:], points[2:]):
            to = lambda p: [(p[k] > b[k]) - (p[k] < b[k]) for k in (0, 1)]
            (ax, ay), (cx, cy) = to(a), to(c)
            d += f"L{b[0] + ax * r:.1f} {b[1] + ay * r:.1f}Q{b[0]:.1f} {b[1]:.1f} {b[0] + cx * r:.1f} {b[1] + cy * r:.1f}"
        x, y = points[-1]
        self.raw(f'<path d="{d}L{x - (7 if head else 0):.1f} {y:.1f}" fill="none" stroke="@ink" stroke-width="{ARROW}"/>')
        if head:
            self.raw(f'<path d="M{x:.1f} {y:.1f}l-11 -4.5v9Z" fill="@ink"/>')

    def plus(self, x, y, r=12):
        self.dot(x, y, r, "card", "boxedge", 1.4)
        self.line([(x - 5, y), (x + 5, y)], width=1.5)
        self.line([(x, y - 5), (x, y + 5)], width=1.5)

    def wave(self, x, y, r=14):
        """A time or position encoding: a circle with one sine wave."""
        self.dot(x, y, r, "card", "boxedge", 1.4)
        self.line([(x + r * .6 * u, y - r * .35 * math.sin(math.pi * u)) for u in [i / 10 - 1 for i in range(21)]], width=1.5)

    def head(self, cx, y, title, sub):
        """An output head: a small network with its name above."""
        self.text(cx, y, title, bold=True)
        left, right = [(cx - 28, y + 24 + i * 24) for i in range(3)], [(cx + 28, y + 36 + i * 24) for i in range(2)]
        for a in left:
            for b in right:
                self.line([a, b], "boxedge", 1.1)
        for p in left + right:
            self.dot(*p, 9.5, "learned", "boxedge", 1.4)
        self.note(cx, y + 102, sub)

    def embed(self, x, y, name, sub, color, into, planned=False):
        """One kind of input through its own MLP into a token, then down to the sequence that starts at height into. x = left edge of the panel."""
        self.text(x + 140, y, name, anchor="end", bold=not planned, color="gray" if planned else "ink")
        self.note(x + 140, y + 18, sub, "end")
        if planned:
            return self.rect(x + 206, y - 11, 24, 32, "none", "gray", 1.2, 3, "3 3")
        self.box(x + 145, y - 12, 44, 34, kind="learned")
        self.text(x + 167, y + 11, "MLP")
        self.arrow(x + 190, x + 204, y + 5)
        self.rect(x + 206, y - 11, 24, 32, color, radius=3)
        self.bend([(x + 232, y + 5), (x + 241, y + 5), (x + 241, into - 8)], head=False, r=6)

    def transformer(self, x, y, w, depth, players=("blue", "red"), steps=("Track", "Frame", "feed")):
        """One transformer block. Every step is norm, step, add. steps, from the bottom up: Track and Frame (attention in the rally transformer,
        rallychain/flight/rally_net.py), Self (plain causal attention, flight/model.py), feed. Returns its height: 590 for the rally, 360 for the flights."""
        high = {"Track": 112, "Frame": 112, "Self": 92, "feed": 54}
        tall = 21 + sum(high[s] + 97 for s in steps)
        self.rect(x, y, w, tall, "block", "edge", 1.5, 14)
        cx, bx, bw, right, at = x + w / 2 - 10, x + 16, w - 52, x + w - 16, y + tall - 2
        for kind in steps:                   # from the bottom up, as in the original transformer drawing
            self.up(cx, at, at - 16)
            self.box(bx, at - 43, bw, 27, kind="learned")
            self.text(cx, at - 23.5, "Layer norm")
            self.up(cx, at - 43, at - 58)
            h = high[kind]
            top = at - 58 - h
            if kind == "feed":
                self.box(bx, top, bw, h, "Feed-forward", f"{2 if 'Self' in steps else 4}× width, GELU", "feed")
            elif kind == "Self":
                self.box(bx, top, bw, h, kind="network")
                self.text(cx, top + 20, "Self-attention", bold=True)
                self.turns(cx - 73, top + 32, 5, 13, 22, 29.5, players)
                self.rect(cx - 76, top + 28, 135, 30, "none", "ink", 2, 1)
                self.text(cx, top + 82, "all tokens so far")
            else:
                self.box(bx, top, bw, h, kind="network")
                self.text(cx, top + 20, kind + " attention", bold=True)
                row = kind == "Track"
                self.tokens(cx - 72.5, top + 29, players + ("yellow",), 7, 18, 16, (21, 18.5), (lambda r, c: r == 2) if row else (lambda r, c: c == 6))
                self.rect(*((cx - 75.5, top + 63, 150, 22) if row else (cx + 50.5, top + 26, 24, 59)), "none", "ink", 2, 1)
                self.text(cx, top + 105, "one track so far" if row else "one moment")
            self.up(cx, top, top - 15)
            self.plus(cx, top - 27)
            self.line([(cx, at - 5), (right, at - 5), (right, top - 27), (cx + 20, top - 27)], width=1.4)
            self.raw(f'<path d="M{cx + 13:.1f} {top - 27:.1f}l9 -4v8Z" fill="@ink"/>')
            at = top - 39
        self.up(cx, at, y)
        self.text(x + w + 8, y + 24, f"×{depth}", TITLE, "start", bold=True)
        return tall

    def key(self, x, y, items, leading=30):
        """Colored dots with names. A color of None is drawn dashed and gray: planned. testing = dashed purple."""
        for i, (color, name) in enumerate(items):
            at = y + i * leading
            if color and color != "testing":
                self.dot(x + 7, at, 7, color)
            else:
                self.raw(f'<circle cx="{x + 7}" cy="{at}" r="6.5" fill="none" stroke="@{color or "gray"}" stroke-width="1.8" stroke-dasharray="4 3"/>')
            self.text(x + 21, at + 6, name, anchor="start", color="ink" if color and color != "testing" else "gray")

    # --- small pictures of models
    def tokens(self, x, y, colors, columns, w=19, h=32, pitch=(22, 38), lit=lambda row, col: True):
        """A grid of tokens, one color per row. None = planned. lit: which ones are at full strength."""
        for r, color in enumerate(colors):
            for c in range(columns):
                at = (x + c * pitch[0], y + r * pitch[1], w, h)
                if color:
                    self.rect(*at, color if lit(r, c) else color + "fade", radius=3)
                else:
                    self.rect(*at, "none", "gray", 1.2, 3, "3 3")

    def numbers(self, x, y, values):
        """A vector that comes out of a network, 128 real values as 16 by 8 cells, 104 wide and 64 high: the larger, the darker (lighter in dark mode)."""
        ranked = sorted(values)
        lo, hi = ranked[len(ranked) // 20], ranked[-len(ranked) // 20]
        for i, v in enumerate(values):
            u = min(max((v - lo) / (hi - lo), 0), 1)
            self.rect(x + i % 16 * 6.5, y + i // 16 * 8, 5.7, 7.2, "gray", radius=1, opacity=round(.12 + .88 * u ** 1.5, 2))

    def pair(self, x, y, w, h, colors=("red", "blue"), columns=1, pitch=0):
        """Tokens that hold two things at once: the two colors touch, h each."""
        for c in range(columns):
            at = x + c * pitch
            self.rect(at, y, w, h, colors[0], radius=3)
            self.rect(at, y + h, w, h, colors[1], radius=3)
            self.rect(at, y + h - 4, w, 4, colors[0], radius=0)
            self.rect(at, y + h, w, 4, colors[1], radius=0)

    def turns(self, x, y, shots, w, h, pitch, players=("red", "blue")):
        """A sequence read left to right: both players at the hit, then the flight, for every shot. The last flight is the one to predict."""
        for i in range(shots):
            at = x + i * pitch
            self.pair(at, y, w, h / 2, players)
            self.rect(at + w + 1.5, y, w, h, "yellow" if i < shots - 1 else "yellowfade", radius=3)

    def tree(self, cx, y, r=20, leaf=2):
        for a in (-1, 1):
            self.line([(cx, y), (cx + a * r, y + r)], width=1.3)
            self.line([(cx + a * r * 1.5, y + 2 * r), (cx + a * r, y + r), (cx + a * r / 2, y + 2 * r)], width=1.3)
        for a, b in ((0, 0), (-1, 1), (1, 1)):
            self.dot(cx + a * r, y + b * r, 6, "card", "ink", 1.4)
        for i, a in enumerate((-1.5, -.5, .5, 1.5)):
            self.rect(cx + a * r - 6, y + 2 * r - 3, 12, 12, "floor" if i == leaf else "floorfade", radius=2)

    # --- pictures
    def picture(self, x, y, w, h, fill="night", radius=8):
        """Opens a picture with rounded corners. Close it with end_picture()."""
        self.clips += 1
        self.raw(f'<clipPath id="clip{self.clips}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}"/></clipPath><g clip-path="url(#clip{self.clips})">')
        self.rect(x, y, w, h, fill, radius=0)

    def end_picture(self):
        self.raw("</g>")

    # --- files
    def svg(self, mode):
        body = re.sub(r"@([a-z]+)", lambda m: COLORS[m[1]][mode], "".join(self.out))
        size = f'width="{WIDTH}" height="{self.height}"'
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" {size} role="img" aria-label="{escape(self.alt, quote=True)}">'
                f'<style>text{{font-family:Helvetica,Arial,"Liberation Sans",sans-serif}}</style><rect {size} fill="{COLORS["page"][mode]}"/>{body}</svg>')

    def save(self, folder="."):
        os.makedirs(folder, exist_ok=True)
        for mode, name in enumerate(("light", "dark")):
            with open(os.path.join(folder, f"{self.name}-{name}.svg"), "w") as out:
                out.write(self.svg(mode))
