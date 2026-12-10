"""3x3 summary figure for a model trained with a different random seed.

Panels follow the paper's labelling conventions exactly: every point is labelled individually
(token with position subscript, e.g. 4₃) at its own coordinates; coincident odd digits are
separated only by zoom insets drawn like the paper's (plotting._utils.zoom_text_inset).
Drawn natively into one figure so every panel uses the same font sizes.
Layout rule applied per panel (independently of where the paper put things): every inset /
legend goes to the emptiest spot of its own panel; if no spot is free, the axes are widened
toward the best corner until one is.

Panels (paper figure in brackets):
  Row 1: (a) token embeddings [5c]   (b) position embeddings [5d]   (c) token+position [5e]
  Rows 2-3, Cols 1-2 (2x2): (d) Q/K space [7 top]
  Row 2, Col 3: (e) V [6d]
  Row 3, Col 3: (f) argmax [10b]

Usage (from the repo root):
    python scripts/seed_grid_figure.py 456 789
Writes plus_last_even_fewer_tokens_seed_<N>/plots/seed_<N>_grid.png (+ .pdf)
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import BigramLanguageModel  # noqa: E402
from plotting._utils import INSET_COLORS, _pos_subscript  # noqa: E402

MODEL_CFG = dict(n_embd=2, block_size=8, num_heads=1, head_size=2)

# ---- one set of font sizes for every panel -------------------------------------------------
FS_TITLE = 10.5
FS_AXIS = 9.5
FS_TICK = 8
FS_LABEL = 8          # point labels (main axes and zoom insets)
FS_INSET = 8          # weight-inset numbers / titles
FS_REGION = 10        # argmax region labels
FS_PANEL = 13         # (a)…(i)
DPI = 300


# =============================================================================================
# model
# =============================================================================================
def resolve_seed_prefix(seed: int, prefix: str | None = None) -> str:
    if prefix is not None:
        return prefix
    for candidate in ("plus_last_even_seed_", "plus_last_even_fewer_tokens_seed_"):
        if (ROOT / f"{candidate}{seed}" / "checkpoints").exists():
            return candidate
    return "plus_last_even_seed_"


def load_seed_model(seed: int, prefix: str | None = None):
    resolved_prefix = resolve_seed_prefix(seed, prefix)
    ckpt = ROOT / f"{resolved_prefix}{seed}" / "checkpoints"
    itos = pickle.load(open(ckpt / "itos.pkl", "rb"))
    val = pickle.load(open(ckpt / "val_sequences.pkl", "rb"))
    model = BigramLanguageModel(vocab_size=len(itos), **MODEL_CFG)
    model.load_state_dict(torch.load(ckpt / "model.pt", weights_only=True))
    model.eval()
    return model, itos, val, resolved_prefix


@torch.no_grad()
def rule_accuracy(model, itos, val_sequences, block_size=8):
    """Fraction of '+' positions whose argmax prediction is the most recent even number in the
    window (only '+' positions with an even number earlier in the window are counted)."""
    plus_id = next(i for i, s in itos.items() if s == "+")
    even_ids = {i for i, s in itos.items() if s != "+" and int(s) % 2 == 0}
    correct = total = 0
    for seq in val_sequences:
        for s in range(0, len(seq) - block_size):
            x = seq[s:s + block_size]
            pred = model(torch.tensor([x]))[0][0].argmax(-1).tolist()
            for t in range(block_size):
                if x[t] == plus_id:
                    evens = [v for v in x[:t] if v in even_ids]
                    if evens:
                        total += 1
                        correct += pred[t] == evens[-1]
    return correct / max(total, 1)


def coincident_groups(E, tol=0.05):
    """Paper's rule: groups of token indices whose embeddings are within `tol` (L2)."""
    groups, seen = [], set()
    for i in range(len(E)):
        if i in seen:
            continue
        g = [j for j in range(len(E)) if j not in seen and np.linalg.norm(E[i] - E[j]) < tol]
        seen.update(g)
        groups.append(g)
    return groups


# =============================================================================================
# geometry helpers (all layout is done in display points)
# =============================================================================================
def _pt_per_px(fig):
    return 72.0 / fig.dpi


def data_to_pt(ax, xy):
    return ax.transData.transform(np.atleast_2d(xy)) * _pt_per_px(ax.figure)


def pt_to_data(ax, pts):
    return ax.transData.inverted().transform(np.atleast_2d(pts) / _pt_per_px(ax.figure))


def ax_box_pt(ax):
    bb = ax.get_window_extent(ax.figure.canvas.get_renderer())
    k = _pt_per_px(ax.figure)
    return np.array([bb.x0, bb.y0, bb.x1, bb.y1]) * k


def frac_to_pt(ax, rect):
    x0, y0, x1, y1 = ax_box_pt(ax)
    fx, fy, fw, fh = rect
    return np.array([x0 + fx * (x1 - x0), y0 + fy * (y1 - y0),
                     x0 + (fx + fw) * (x1 - x0), y0 + (fy + fh) * (y1 - y0)])


def text_size_pt(fig, s, fontsize, bold):
    t = fig.text(0, 0, s, fontsize=fontsize, fontweight="bold" if bold else "normal")
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    k = _pt_per_px(fig)
    return bb.width * k + 6.0, bb.height * k * 0.9 + 2.0    # glyph box + clear gap to neighbours


def _overlap_area(b, boxes):
    if len(boxes) == 0:
        return 0.0
    boxes = np.asarray(boxes)
    w = np.clip(np.minimum(b[2], boxes[:, 2]) - np.maximum(b[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(b[3], boxes[:, 3]) - np.maximum(b[1], boxes[:, 1]), 0, None)
    return float((w * h).sum())


def square_limits(ax, pts, margin=0.14):
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    half = max((hi - lo).max() / 2, 0.25) * (1 + 2 * margin)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)


def expand_toward(ax, sx, sy, f):
    """Grow the (square) limits by factor f, keeping the edges opposite (sx, sy) fixed."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    dx, dy = (x1 - x0) * (f - 1), (y1 - y0) * (f - 1)
    def grow(lo, hi, s, d):
        if s > 0:
            return lo, hi + d
        if s < 0:
            return lo - d, hi
        return lo - d / 2, hi + d / 2
    ax.set_xlim(*grow(x0, x1, sx, dx))
    ax.set_ylim(*grow(y0, y1, sy, dy))


# =============================================================================================
# label boxes (used to find free space for insets)
# =============================================================================================
class Lbl:
    def __init__(self, text, xy, color, bold, fs=FS_LABEL):
        self.text, self.xy, self.color, self.bold, self.fs = text, np.asarray(xy, float), color, bold, fs


def label_boxes(ax, labels):
    """Boxes (pt) of labels if drawn at their anchors — used to find free space for insets."""
    out = []
    for l in labels:
        c = data_to_pt(ax, l.xy)[0]
        w, h = text_size_pt(ax.figure, l.text, l.fs, l.bold)
        out.append([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
    return np.array(out).reshape(-1, 4)


CANDIDATES = [(1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0)]


def data_to_frac(ax, xy):
    return ax.transAxes.inverted().transform(ax.transData.transform(np.atleast_2d(xy)))[0]


def _rect_for(cand, w, h, m=0.03):
    sx, sy = cand
    x = {1: 1 - m - w, -1: m, 0: 0.5 - w / 2}[sx]
    y = {1: 1 - m - h, -1: m, 0: 0.5 - h / 2}[sy]
    return [x, y, w, h]


def _grid_rects(w, h, m=0.025, n=19):
    xs = np.linspace(m, max(1 - m - w, m), n)
    ys = np.linspace(m, max(1 - m - h, m), n)
    return [[float(x), float(y), w, h] for x in xs for y in ys]


def _gap_to(rect, near):
    """Distance (axes fraction) from `near` to the nearest point of `rect`: 0 when adjacent."""
    cx = min(max(near[0], rect[0]), rect[0] + rect[2])
    cy = min(max(near[1], rect[1]), rect[1] + rect[3])
    return float(np.hypot(near[0] - cx, near[1] - cy))


def find_free_rect(ax, labels_fn, w, h, pad=(0, 0, 0, 0), avoid_pt=(), near=None,
                   corners=None, beside=False, accept=None, allow_expand=True):
    """Free spot (axes fraction) for a w x h inset.

    near: source point in axes fraction (a zoom inset's cluster). The free spot CLOSEST to it
          wins (any direction), so the inset sits next to what it magnifies. Without it, the
          8 corner/edge slots are used (legends).
    beside: with `near`, keep the inset left/right of the source (used for the stacked pair in
          panel c, so the lower inset's connectors never cut through the upper inset).
    corners: restrict to these corner slots, e.g. [(-1, -1)] to pin an inset bottom-left
          (the weight heatmaps, which sit in the same corner in every panel).
    pad: extra fraction (left, bottom, right, top) occupied around the rect (titles, axis labels).
    avoid_pt: boxes (pt) the inset must not cover (other insets, the zoom source).
    accept: optional rect -> bool filter (e.g. "my connectors must not cross the other inset").
    If nothing is free, the limits are widened away from the source until something is.
    """
    def best_rect():
        boxes = label_boxes(ax, labels_fn())          # labels depend on the limits: recompute

        def score(rect):
            r = [rect[0] - pad[0], rect[1] - pad[1],
                 rect[2] + pad[0] + pad[2], rect[3] + pad[1] + pad[3]]
            b = frac_to_pt(ax, r)
            return _overlap_area(b, boxes) + 5 * _overlap_area(b, avoid_pt)

        if corners is not None:
            tiers = [[_rect_for(c, w, h) for c in corners]]
        elif near is not None:
            grid = _grid_rects(w, h)
            if beside:
                def side_ok(r, gx, gy):
                    horiz = r[0] >= near[0] + gx or r[0] + r[2] <= near[0] - gx
                    vert = r[1] - gy <= near[1] <= r[1] + r[3] + gy
                    return horiz and vert
                tiers = [[r for r in grid if side_ok(r, 0.08, 0.06)],
                         [r for r in grid if side_ok(r, 0.08, 0.25)],
                         [r for r in grid if side_ok(r, 0.05, 1.0)]]
            else:
                # any direction; a small gap so the connector lines have some length
                tiers = [[r for r in grid if _gap_to(r, near) >= 0.06], grid]
        else:
            tiers = [[_rect_for(c, w, h) for c in CANDIDATES]]
        if accept is not None:
            tiers = [[r for r in t if accept(r)] for t in tiers]
        for cands in tiers:
            scored = [(score(r), r) for r in cands]
            free = [(_gap_to(r, near) if near is not None else 0.0, s, r) for s, r in scored if s < 1]
            if free:
                g, s, r = min(free, key=lambda t: (round(t[0], 3), t[1]))
                return r, 0.0
        # nothing free: least-covered spot (from the loosest tier that has any candidates)
        pool = next((t for t in reversed(tiers) if t), None) or _grid_rects(w, h)
        s, r = min(((score(r), r) for r in pool), key=lambda t: t[0])
        return r, s

    rect, miss = best_rect()
    if miss < 1 or not allow_expand:
        return rect
    lims = ax.get_xlim(), ax.get_ylim()
    # grow the axes away from the source so empty canvas opens up next to it
    if corners is not None:
        dirs = list(corners)                      # grow toward the pinned corner: it empties first
    elif near is None:
        dirs = CANDIDATES[:4]
    else:
        dirs = [(1 if near[0] < 0.5 else -1, 1 if near[1] < 0.5 else -1),
                (0, 1 if near[1] < 0.5 else -1), (1 if near[0] < 0.5 else -1, 0)]
    for f in np.arange(1.08, 2.01, 0.08):
        trial = []
        for c in dirs:
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
            expand_toward(ax, c[0], c[1], f)
            r, s = best_rect()
            trial.append((s, c, r))
        s, c, r = min(trial, key=lambda t: t[0])
        if s < 1:
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
            expand_toward(ax, c[0], c[1], f)
            return best_rect()[0]
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
    return rect


def style_scatter(ax, title):
    ax.set_title(title, fontsize=FS_TITLE)
    ax.set_xlabel("Dim 0", fontsize=FS_AXIS)
    ax.set_ylabel("Dim 1", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.5, zorder=0.5)
    ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.5, zorder=0.5)
    ax.grid(True, alpha=0.25)


# =============================================================================================
# labels (paper convention: every point labelled individually at its own coordinates)
# =============================================================================================
def draw_at(ax, labels, zorder=4):
    for l in labels:
        ax.text(l.xy[0], l.xy[1], l.text, fontsize=l.fs, fontweight="bold" if l.bold else "normal",
                color=l.color, ha="center", va="center", zorder=zorder)


def tokpos_labels(XY, itos, color, bold, V, T):
    return [Lbl(str(itos[t]) + _pos_subscript(p), XY[t * T + p], color, bold)
            for t in range(V) for p in range(T)]


def zoom_source_box(ax, pts, pad, src_half_pt=(9, 6)):
    """Source box (data x0, y0, x1, y1) as the paper's link_inset sizes it: at least the zoom
    extent, at least src_half_pt (points) so it stays visible around text labels."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    half = max(np.linalg.norm(pts - c, axis=1).max(), 1e-6) * pad
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px_per_pt = ax.figure.dpi / 72.0
    hw = max(half, src_half_pt[0] * px_per_pt * (x1 - x0) / bb.width)
    hh = max(half, src_half_pt[1] * px_per_pt * (y1 - y0) / bb.height)
    return np.array([c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh])


def hull_connectors(src_frac, rect):
    """Connector segments (axes fraction) between a source box (x0,y0,x1,y1) and an inset rect
    (x,y,w,h): the convex-hull edges that join one box to the other."""
    from scipy.spatial import ConvexHull
    x0, y0, x1, y1 = src_frac
    S = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    r = rect
    I = np.array([[r[0], r[1]], [r[0] + r[2], r[1]], [r[0] + r[2], r[1] + r[3]], [r[0], r[1] + r[3]]])
    P = np.vstack([S, I])
    try:
        hull = ConvexHull(P)
    except Exception:
        return []
    return [(P[a], P[b]) for a, b in hull.simplices if (a < 4) != (b < 4)]


def seg_hits_rect(p, q, rect, shrink=0.004):
    t = np.linspace(0, 1, 80)[:, None]
    s = p + t * (q - p)
    x, y, w, h = rect
    return bool(((s[:, 0] > x + shrink) & (s[:, 0] < x + w - shrink)
                 & (s[:, 1] > y + shrink) & (s[:, 1] < y + h - shrink)).any())


def rects_overlap(a, b, margin=0.015):
    return not (a[0] + a[2] + margin <= b[0] or b[0] + b[2] + margin <= a[0]
                or a[1] + a[3] + margin <= b[1] or b[1] + b[3] + margin <= a[1])


def paper_zoom(ax, pts, texts, rect, color, pad, lw=1.1, dup_frac=0.35, src_half_pt=(9, 6)):
    """Zoom inset in the paper's style (content and look of plotting._utils.zoom_text_inset /
    link_inset): tick-less box, bold labels at their own coordinates, near-duplicates nudged
    sideways, inset border + source box + connectors in `color`.

    Connectors: the two outer edges of the convex hull around source box and inset, i.e. the
    lines run from whichever corners face each other (upper-right, lower-left, ...), so the
    inset can sit in any direction from its cluster without the lines crossing either box.
    """
    from matplotlib.patches import ConnectionPatch
    from scipy.spatial import ConvexHull
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    R = max(np.linalg.norm(pts - c, axis=1).max(), 1e-6)
    # paper: points closer than dup_frac x radius are nudged apart sideways
    nudge, done = np.zeros(len(pts)), set()
    for i in range(len(pts)):
        if i in done:
            continue
        dup = [j for j in range(len(pts))
               if j not in done and np.linalg.norm(pts[j] - pts[i]) < dup_frac * R]
        for k, j in enumerate(dup):
            nudge[j] = 0.95 * FS_LABEL * (k - (len(dup) - 1) / 2)
        done.update(dup)
    ins = ax.inset_axes(rect)
    for lbl, (px, py), dx in zip(texts, pts, nudge):
        ins.annotate(lbl, (px, py), xytext=(dx, 0), textcoords="offset points", fontsize=FS_LABEL,
                     fontweight="bold", color="black", ha="center", va="center", zorder=4)
    half = R * pad
    ins.set_xlim(c[0] - half, c[0] + half)
    ins.set_ylim(c[1] - half, c[1] + half)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)

    # source box (paper: at least the zoom extent, at least src_half_pt so it shows around text)
    sx0, sy0, sx1, sy1 = zoom_source_box(ax, pts, pad, src_half_pt)
    ax.add_patch(Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fill=False, edgecolor=color,
                           linewidth=lw, zorder=6))

    # connectors along the silhouette of {source box, inset}
    ax.figure.canvas.draw()
    src_data = np.array([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]])
    ins_axes = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    S = ax.transData.transform(src_data)
    I = ins.transAxes.transform(ins_axes)
    hull = ConvexHull(np.vstack([S, I]))
    for a, b in hull.simplices:
        if (a < 4) == (b < 4):
            continue                                   # edge of one box, not a connector
        si, ii = (a, b - 4) if a < 4 else (b, a - 4)
        ax.figure.add_artist(ConnectionPatch(
            xyA=ins_axes[ii], coordsA=ins.transAxes, xyB=src_data[si], coordsB=ax.transData,
            color=color, linewidth=0.75 * lw, alpha=0.9))
    return ins


def _source_box(ax, pts, half_pt=12):
    s = data_to_pt(ax, pts.mean(0))[0]
    return [s[0] - half_pt, s[1] - half_pt, s[0] + half_pt, s[1] + half_pt]


# =============================================================================================
# panels
# =============================================================================================
def panel_tokens(ax, tok, itos, odd):
    """Paper Fig. 5c: bold token labels; inset magnifying the coincident odd digits."""
    style_scatter(ax, f"Token Embeddings (vocab={len(itos)})")
    square_limits(ax, tok)
    labels = lambda: [Lbl(str(itos[i]), tok[i], "black", True) for i in range(len(itos))]
    if odd:
        P = tok[odd]
        rect = find_free_rect(ax, lambda: [l for i, l in enumerate(labels()) if i not in odd],
                              0.26, 0.26, avoid_pt=[_source_box(ax, P)],
                              near=data_to_frac(ax, P.mean(0)))
        ax.figure.canvas.draw()
        paper_zoom(ax, P, [str(itos[t]) for t in odd], rect, "black", pad=1.3)
    draw_at(ax, labels())


def panel_positions(ax, pos):
    """Paper Fig. 5d: bold P0..P7 labels."""
    style_scatter(ax, f"Position Embeddings (block_size={len(pos)})")
    square_limits(ax, pos)
    draw_at(ax, [Lbl(f"P{i}", pos[i], "black", True) for i in range(len(pos))])


def panel_tokpos(ax, E, itos, V, T, odd):
    """Paper Fig. 5e: every token+position point labelled (bold black, t_p); the coincident odd
    digits at positions 4 (blue) and 3 (orange) magnified in two insets. Each inset takes the
    nearest free spot to its cluster; neither inset's connector lines may cross the other inset."""
    style_scatter(ax, "Token+Position: Raw (all tokens)")
    square_limits(ax, E)
    labels = lambda: tokpos_labels(E, itos, "black", True, V, T)
    if odd:
        zoom_pos = [T // 2, T // 2 - 1]
        pad_zoom = 1.5
        odd_set = set(odd)
        # obstacles: every label except the zoomed odd points (those sit inside the source boxes)
        others = lambda: [l for k, l in enumerate(labels())
                          if not (k // T in odd_set and k % T in zoom_pos)]
        P = {p: np.array([E[t * T + p] for t in odd]) for p in zoom_pos}
        avoid = [_source_box(ax, P[p]) for p in zoom_pos]
        w = h = 0.19

        def src_frac(p):
            x0, y0, x1, y1 = zoom_source_box(ax, P[p], pad_zoom)
            (a, b), (c, d) = data_to_frac(ax, [x0, y0]), data_to_frac(ax, [x1, y1])
            return (a, b, c, d)

        rect1 = find_free_rect(ax, others, w, h, avoid_pt=avoid,
                               near=data_to_frac(ax, P[zoom_pos[0]].mean(0)))

        def ok2(r):
            if rects_overlap(r, rect1):
                return False
            if any(seg_hits_rect(p, q, rect1) for p, q in hull_connectors(src_frac(zoom_pos[1]), r)):
                return False                       # my connectors would cut through inset 1
            return not any(seg_hits_rect(p, q, r)  # inset 1's connectors would cut through me
                           for p, q in hull_connectors(src_frac(zoom_pos[0]), rect1))

        rect2 = find_free_rect(ax, others, w, h, avoid_pt=avoid + [frac_to_pt(ax, rect1)],
                               near=data_to_frac(ax, P[zoom_pos[1]].mean(0)), accept=ok2,
                               allow_expand=False)  # keep the limits rect1 was placed under
        ax.figure.canvas.draw()
        for k, (p, rect) in enumerate(zip(zoom_pos, [rect1, rect2])):
            paper_zoom(ax, P[p], [str(itos[t]) + _pos_subscript(p) for t in odd], rect,
                       INSET_COLORS[k % len(INSET_COLORS)], pad=pad_zoom)
    draw_at(ax, labels())


def panel_qkv(ax, pts, W, name, color, itos, V, T):
    """Paper Fig. 6b-d: all token+position labels in the space colour; weight heatmap inset."""
    style_scatter(ax, name)
    square_limits(ax, pts)
    labels = lambda: tokpos_labels(pts, itos, color, False, V, T)
    w = h = 0.23
    pad = (0.05, 0.05, 0.0, 0.07)               # 'hs' left, 'C' below, title above
    # same corner in every Q/K/V panel; the axes grow toward it if labels are in the way
    rect = find_free_rect(ax, labels, w, h, pad=pad, corners=[(-1, -1)])
    # keep the inset's title / 'hs' / 'C' labels inside the panel
    rect[0] = float(np.clip(rect[0], pad[0] + 0.02, 0.98 - w - pad[2]))
    rect[1] = float(np.clip(rect[1], pad[1] + 0.02, 0.98 - h - pad[3]))
    ax.figure.canvas.draw()
    ins = ax.inset_axes(rect)
    sns.heatmap(W, cmap="viridis", cbar=False, annot=True, fmt=".1f",
                annot_kws={"size": FS_INSET}, xticklabels=False, yticklabels=False, ax=ins)
    ins.set_title(rf"$\mathbf{{W}}_{{{name}}}$", fontsize=FS_INSET + 1, pad=2)
    ins.set_xlabel("C", fontsize=FS_INSET, labelpad=1)
    ins.set_ylabel("hs", fontsize=FS_INSET, labelpad=1)
    ins.set_xticks([]); ins.set_yticks([])
    draw_at(ax, labels())


def panel_qk_focus(ax, Q, K, itos, V, T, focus_pos=3):
    """Paper Fig. 7 (top), focused as in plotting/09 plot_qk_embedding_space_focused_query:
    green background = dot product of (x, y) with the focus query +_{focus_pos}; other queries
    light blue; keys at positions < focus_pos red, keys at positions >= focus_pos grey."""
    t_plus = next(i for i, s in itos.items() if s == "+")
    idx_focus = t_plus * T + focus_pos
    focus_name = "+" + _pos_subscript(focus_pos)
    style_scatter(ax, f"Q and K Embedding Space\nfocus on query {focus_name}; "
                      f"keys at position ≥ {focus_pos} grey")
    # tight, non-square limits around the data (square_limits wasted the short axis on empty space)
    pts = np.vstack([Q, K])
    lo, hi = pts.min(0), pts.max(0)
    m = 0.06 * (hi - lo)
    ax.set_xlim(lo[0] - m[0], hi[0] + m[0])
    ax.set_ylim(lo[1] - m[1], hi[1] + m[1])
    # green background: dot product of every (x, y) with the focus query
    q_focus = Q[idx_focus]
    gx, gy = np.meshgrid(np.linspace(*ax.get_xlim(), 200), np.linspace(*ax.get_ylim(), 200))
    ax.pcolormesh(gx, gy, gx * q_focus[0] + gy * q_focus[1], cmap="Greens", shading="auto", zorder=0)

    def key_color(i):
        return "red" if (i % T < focus_pos or i == idx_focus) else "#666666"

    def labels_fn():
        out = []
        for i in range(V * T):
            name = str(itos[i // T]) + _pos_subscript(i % T)
            if i == idx_focus:
                out.append(Lbl(name, Q[i], "blue", True, fs=FS_LABEL + 4))
            else:
                out.append(Lbl(name, Q[i], "#A0C4E8", False))
            out.append(Lbl(name, K[i], key_color(i), False))
        return out
    labels = labels_fn
    handles = [Patch(facecolor="blue", edgecolor="black", label=f"Query {focus_name}"),
               Patch(facecolor="#A0C4E8", edgecolor="black", label="Other queries"),
               Patch(facecolor="red", edgecolor="black", label=f"Key (position < {focus_pos})")]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=FS_LABEL + 0.5)
    ax.figure.canvas.draw()
    bb = leg.get_window_extent(ax.figure.canvas.get_renderer())
    axbb = ax.get_window_extent(ax.figure.canvas.get_renderer())
    w, h = bb.width / axbb.width, bb.height / axbb.height
    leg.remove()
    # allow_expand=False: the legend must not widen the limits and hide the data
    rect = find_free_rect(ax, labels, w, h, pad=(0.01, 0.01, 0.01, 0.01), allow_expand=False)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(rect[0], rect[1]),
              fontsize=FS_LABEL + 0.5, borderaxespad=0)
    draw_at(ax, labels())


@torch.no_grad()
def output_landscape(model, tok, pos, W_V, grid_resolution=80, extent_margin=0.5):
    """Same grid / extent as the paper's plot_output_landscape_summary."""
    E = (tok[:, None, :] + pos[None, :, :]).reshape(-1, 2)
    allp = np.vstack([E, E, E @ W_V.T])
    x_min, y_min = allp.min(0) - extent_margin
    x_max, y_max = allp.max(0) + extent_margin
    xc, yc = (x_min + x_max) / 2, (y_min + y_max) / 2
    half = max(x_max - x_min, y_max - y_min) / 2
    ext = (xc - half, xc + half, yc - half, yc + half)
    xs = np.linspace(ext[0], ext[1], grid_resolution)
    ys = np.linspace(ext[2], ext[3], grid_resolution)
    xx, yy = np.meshgrid(xs, ys)
    g = torch.tensor(np.stack([xx.ravel(), yy.ravel()], 1), dtype=torch.float32)
    h = g + model.ffwd(g)
    logits = model.lm_head(h).numpy()
    p = np.exp(logits - logits.max(1, keepdims=True))
    return xx, yy, p / p.sum(1, keepdims=True), ext


def _style_map(ax, ext, title):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_title(title, fontsize=FS_TITLE)
    ax.set_xlabel("Dim 0", fontsize=FS_AXIS)
    ax.set_ylabel("Dim 1", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.axhline(0, color="black", ls="--", lw=0.8, alpha=0.7, zorder=5)
    ax.axvline(0, color="black", ls="--", lw=0.8, alpha=0.7, zorder=5)


def panel_entropy(ax, xx, yy, probs, ext, res):
    ent = -(probs * np.log(probs + 1e-12)).sum(1).reshape(res, res)
    im = ax.pcolormesh(xx, yy, ent, cmap="inferno", shading="auto")
    _style_map(ax, ext, "Prediction entropy")
    cax = ax.inset_axes([1.03, 0.0, 0.045, 1.0])
    cb = ax.figure.colorbar(im, cax=cax)
    cb.ax.set_title("nats", fontsize=FS_AXIS, pad=4)
    cb.ax.tick_params(labelsize=FS_TICK)


def argmax_cmap(V):
    import matplotlib.colors as mcolors
    base = matplotlib.colormaps["tab20"].resampled(V)      # paper: get_cmap("tab20", V)
    cmap = mcolors.ListedColormap([base(i) for i in range(V)])
    return cmap, mcolors.BoundaryNorm(np.arange(-0.5, V + 0.5), cmap.N)


def panel_argmax(ax, xx, yy, probs, ext, res, itos):
    V = len(itos)
    cmap, norm = argmax_cmap(V)
    am = probs.argmax(1).reshape(res, res)
    ax.pcolormesh(xx, yy, am, cmap=cmap, norm=norm, shading="auto")
    _style_map(ax, ext, "Argmax prediction")
    dx, dy = (ext[1] - ext[0]) / res, (ext[3] - ext[2]) / res
    for t in range(V):
        lab, n = ndimage.label(am == t)
        for r in range(1, n + 1):
            m = lab == r
            if m.sum() < 60:                    # paper: min_region_pixels=60
                continue
            # put the label at the region's most interior pixel (centroid can fall outside)
            dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
            cy, cx = np.unravel_index(dist.argmax(), dist.shape)
            ax.text(ext[0] + (cx + .5) * dx, ext[2] + (cy + .5) * dy, str(itos[t]),
                    fontsize=FS_REGION, ha="center", va="center", color="white", weight="bold",
                    zorder=6, path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    return cmap, norm


# =============================================================================================
# figure
# =============================================================================================
@torch.no_grad()
def make_grid(seed: int, prefix: str | None = None):
    model, itos, val, resolved_prefix = load_seed_model(seed, prefix=prefix)
    acc = rule_accuracy(model, itos, val)
    print(f"seed {seed}: vocab={len(itos)}, rule accuracy at '+' positions = {acc:.1%}")

    tok = model.token_embedding.weight.numpy().astype(float)
    pos = model.position_embedding_table.weight.numpy().astype(float)
    head = model.sa_heads.heads[0]
    W_Q, W_K, W_V = (head.query.weight.numpy(), head.key.weight.numpy(), head.value.weight.numpy())
    V, T = tok.shape[0], pos.shape[0]
    E = (tok[:, None, :] + pos[None, :, :]).reshape(-1, 2)
    Q, K, Vv = E @ W_Q.T, E @ W_K.T, E @ W_V.T
    groups = [g for g in coincident_groups(tok) if len(g) > 1]
    odd = max(groups, key=len) if groups else []
    print("  coincident token group:", [itos[t] for t in odd])

    cell = 4.3
    W = 3 * cell
    fig = plt.figure(figsize=(W, 3 * cell + 1.3 + 0.45), dpi=100)
    H = fig.get_figheight()

    def _box(r, c, span=1):
        sz = (span - 1) * cell + 3.2
        l = (c * cell + 0.75) / W
        b = (1.3 + (2 - (r + span - 1)) * cell + 0.55) / H
        return [l, b, sz / W, sz / H]

    specs = [
        _box(0, 0),          # (a) token embeddings
        _box(0, 1),          # (b) position embeddings
        _box(0, 2),          # (c) token+position
        _box(1, 0, span=2),  # (d) Q/K space (2x2)
        _box(1, 2),          # (e) V
        _box(2, 2),          # (f) argmax prediction
    ]
    # panel (d): focused query with the green dot-product background (paper Fig. 7 bottom)
    axes = [fig.add_axes(rect) if k != 3 else None for k, rect in enumerate(specs)]
    ax_focus = fig.add_axes(specs[3])

    panel_tokens(axes[0], tok, itos, odd)
    panel_positions(axes[1], pos)
    panel_tokpos(axes[2], E, itos, V, T, odd)
    panel_qk_focus(ax_focus, Q, K, itos, V, T)
    panel_qkv(axes[4], Vv, W_V, "V", "green", itos, V, T)
    res = 80
    xx, yy, probs, ext = output_landscape(model, tok, pos, W_V, res)
    cmap, norm = panel_argmax(axes[5], xx, yy, probs, ext, res, itos)

    for k, (rect, ax) in enumerate(zip(specs, axes)):
        l, b, w, h = rect
        fig.text(l - 0.64 / W, b + h + 0.32 / H, f"({'abcdef'[k]})",
                 fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left")

    fig.legend(handles=[Patch(facecolor=cmap(norm(i)), label=str(itos[i])) for i in range(V)],
               loc="lower center", ncol=min(V, 12), fontsize=FS_AXIS, title="Predicted token (f)",
               title_fontsize=FS_AXIS, frameon=True, bbox_to_anchor=(0.5, 0.42 / H))
    fig.suptitle(f"Seed {seed}", fontsize=14, fontweight="bold", y=1 - 0.12 / H)

    out = ROOT / f"{resolved_prefix}{seed}" / "plots"
    out.mkdir(exist_ok=True)
    for ext_ in ("png", "pdf"):
        fig.savefig(out / f"seed_{seed}_grid.{ext_}", dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"  saved {out / f'seed_{seed}_grid.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default=None, help="Seed folder prefix (auto-detected if omitted)")
    parser.add_argument("seeds", nargs="*", type=int, help="Seed numbers (default: 456 789)")
    args = parser.parse_args()
    seeds = args.seeds or [456, 789]
    for s in seeds:
        make_grid(s, prefix=args.prefix)
