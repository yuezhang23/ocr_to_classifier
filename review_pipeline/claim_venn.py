"""Per-paper Venn of who asserts each claim, drawn with Pillow.

Five sources cannot go in a Venn — three circles is the last honest count — so the
three external baselines merge into one set and the diagram answers the question the
report is actually about: of this paper's claims, what share do the ICLR reviewers,
`our_pipeline` and the external baselines share, and what does each hold alone?

Every claim sits in exactly one of the seven regions, so they sum to 100%. Pillow is
used rather than matplotlib because it is already a declared dependency of this repo;
the drawing is supersampled and downscaled, which is what gives clean edges.

Two renderers, one geometry: `render` draws a single paper large, `render_grid` tiles
every paper into one image with a row per human accept/reject decision, so the two
populations can be compared at a glance.

Colors are categorical slots 1-3 of the validated reference palette (validator: all
checks pass all-pairs, light mode; aqua carries a contrast WARN against the surface,
so the caller must also ship the region table as relief).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)

# --- palette (light mode, validated) --------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
SETS = (
    ("H", "Human (ICLR)", "#2a78d6"),
    ("O", "our_pipeline", "#eb6834"),
    ("B", "Baselines", "#1baf7a"),
)
FILL_ALPHA = 92          # readable where two fills overlap without muddying three

_FONTS = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
)

# The seven regions, in reading order, with the label each gets.
REGIONS = (
    ("H", "Human only"),
    ("O", "our_pipeline only"),
    ("B", "Baselines only"),
    ("HO", "Human + our_pipeline"),
    ("HB", "Human + baselines"),
    ("OB", "our_pipeline + baselines"),
    ("HOB", "all three"),
)

_BASELINES = ("ai_scientist", "deepreview", "reva")

# Region labels are drawn inside circles: the full taxonomy names do not fit.
_TOPIC_SHORT = {
    "novelty/originality": "novelty",
    "soundness/theory": "soundness",
    "baselines/comparison": "baselines",
    "experiments/datasets": "experiments",
    "statistical rigor": "stats",
    "reproducibility": "repro",
    "efficiency/cost": "efficiency",
    "clarity/presentation": "clarity",
    "generalization/robustness": "generality",
    "related work": "rel. work",
    "limitations/impact": "limitations",
    "ablation": "ablation",
    "other": "other",
}

# Offsets from the diagram centre, expressed for a radius of 150 and scaled linearly.
# Keeping them in one place is what lets the single and grid renderers stay identical.
_R0 = 150.0
_CENTRES = {"H": (0, -62), "O": (-72, 60), "B": (72, 60)}
_ANCHORS = {"H": (0, -148), "O": (-148, 118), "B": (148, 118),
            "HO": (-92, -24), "HB": (92, -24), "OB": (0, 128), "HOB": (0, 26)}


def region_counts(claims: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Bucket a paper's claims into the seven Venn regions by source membership."""
    counts = {key: 0 for key, _ in REGIONS}
    for claim in claims:
        srcs = set(claim["sources"])
        key = ("H" if "human" in srcs else "") \
            + ("O" if "our_pipeline" in srcs else "") \
            + ("B" if srcs.intersection(_BASELINES) else "")
        if key:
            counts[key] += 1
    return counts


def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    for path in _FONTS:
        try:
            return ImageFont.truetype(path, size, index=1 if bold and path.endswith(".ttc") else 0)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fills(fd, cx: float, cy: float, r: float) -> None:
    for key, _, hexcol in SETS:
        dx, dy = _CENTRES[key]
        k = r / _R0
        x, y = cx + dx * k, cy + dy * k
        rgb = tuple(int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
        fd.ellipse([x - r, y - r, x + r, y + r], fill=rgb + (FILL_ALPHA,))


def _outlines(d, cx: float, cy: float, r: float, width: int) -> None:
    for key, _, hexcol in SETS:  # outlines carry identity where the fills blend
        dx, dy = _CENTRES[key]
        k = r / _R0
        x, y = cx + dx * k, cy + dy * k
        d.ellipse([x - r, y - r, x + r, y + r], outline=hexcol, width=width)


def _region_labels(d, cx: float, cy: float, r: float, counts: dict[str, int],
                   f_pct, f_n=None, topics: dict[str, Any] | None = None,
                   f_topic=None, max_topics: int = 2) -> None:
    """Percentage, count, and optionally what the region's claims are *about*.

    The topic lines are what turn "28% of this paper's claims are shared" into
    something actionable, but they only fit on the large single-paper diagram —
    callers drawing small cells pass no `topics` and get numbers alone.
    """
    total = sum(counts.values()) or 1
    k = r / _R0
    for key, _label in REGIONS:
        dx, dy = _ANCHORS[key]
        x, y = cx + dx * k, cy + dy * k
        n = counts[key]
        if not n:  # an empty region gets a muted dash, not a distracting 0%
            d.text((x, y), "–", font=f_n or f_pct, fill=INK_MUTED, anchor="mm")
            continue
        off = 9 * k if f_n else 0
        d.text((x, y - off), f"{100 * n / total:.0f}%", font=f_pct, fill=INK, anchor="mm")
        if f_n:
            d.text((x, y + 13 * k), str(n), font=f_n, fill=INK_MUTED, anchor="mm")
        if not topics or n < 2:  # one claim's topic is noise, not a profile
            continue
        top = topics.get(key)
        if not top:
            continue
        ty = y + 28 * k
        for name, cnt in top.most_common(max_topics):
            d.text((x, ty), f"{_TOPIC_SHORT.get(name, name)} ×{cnt}",
                   font=f_topic or f_n, fill=INK_MUTED, anchor="mm")
            ty += 15 * k


def _legend(d, x: float, y: float, size: int, gap: int) -> None:
    """Direct labels: a colour chip beside a name in text ink, never colour alone."""
    f = _font(size)
    chip = size * 0.8
    for _key, name, hexcol in SETS:
        d.ellipse([x, y - chip / 2, x + chip, y + chip / 2], fill=hexcol)
        x += chip + size * 0.4
        d.text((x, y), name, font=f, fill=INK_MUTED, anchor="lm")
        x += d.textlength(name, font=f) + gap


def render(pid: str, counts: dict[str, int], path: Path, scale: int = 3,
           topics: dict[str, Any] | None = None) -> bool:
    """Draw one paper's Venn to `path`. Returns False if Pillow is unavailable.

    `topics` maps a region key to a Counter of the topics its claims carry; when
    supplied each region names its top two beneath the count.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # charts are a nicety; the report must still build
        logger.warning("Pillow not installed, skipping Venn charts")
        return False

    total = sum(counts.values()) or 1
    w, h = 720 * scale, 566 * scale
    r, cx, cy = 150 * scale, w // 2, 268 * scale

    img = Image.new("RGBA", (w, h), SURFACE)
    fills = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _fills(ImageDraw.Draw(fills), cx, cy, r)
    img = Image.alpha_composite(img, fills).convert("RGB")

    d = ImageDraw.Draw(img)
    _outlines(d, cx, cy, r, 2 * scale)
    _region_labels(d, cx, cy, r, counts, _font(23 * scale, bold=True), _font(15 * scale),
                   topics=topics, f_topic=_font(13 * scale))

    d.text((28 * scale, 24 * scale), f"Paper {pid} — {total} claims",
           font=_font(24 * scale, bold=True), fill=INK, anchor="lm")
    d.text((28 * scale, 50 * scale),
           "share of this paper's claims, by which sources assert them",
           font=_font(15 * scale), fill=INK_MUTED, anchor="lm")
    d.text((28 * scale, h - 62 * scale),
           "Baselines = a claim asserted by AI-Scientist, DeepReview or REva",
           font=_font(15 * scale), fill=INK_MUTED, anchor="lm")
    _legend(d, 28 * scale, h - 34 * scale, 17 * scale, 34 * scale)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((w // scale, h // scale), Image.LANCZOS).save(path)
    return True


def render_grid(bands: Sequence[tuple[str, Sequence[tuple[str, dict[str, int]]]]],
                path: Path, scale: int = 2, wrap: int | None = None,
                unit: str = "papers", cell_prefix: str = "Paper ",
                title: str = "Which sources assert each claim, per paper, "
                             "split by the real ICLR decision",
                subtitle: str = "each cell: share of that paper's claims falling in each "
                                "region; Baselines = a claim asserted by AI-Scientist, "
                                "DeepReview or REva") -> bool:
    """Tile every paper into one image: one band (row) per human decision.

    `bands` is [(band label, [(paper id, region counts), ...]), ...]. Cells keep the
    percentage only — the count is in the cell title and the exact numbers live in the
    per-paper region tables — because at this size two stacked numbers per region stop
    being readable.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        logger.warning("Pillow not installed, skipping the Venn grid")
        return False

    cols = wrap or max((len(cells) for _, cells in bands), default=0)
    if not cols:
        return False
    # rows each band needs once its cells wrap at `cols`
    band_rows = [max(1, -(-len(cells) // cols)) for _, cells in bands]

    cell_w, cell_h = 318 * scale, 322 * scale
    head_h, pad_l, pad_r = 40 * scale, 34 * scale, 34 * scale
    top = 104 * scale                       # title + shared legend
    w = pad_l + cols * cell_w + pad_r
    h = top + sum(head_h + n * cell_h for n in band_rows) + 30 * scale

    img = Image.new("RGBA", (w, h), SURFACE)
    fills = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fills)
    r = 88 * scale
    centres: list[tuple[float, float, str, dict[str, int]]] = []
    band_tops: list[float] = []
    y = top
    for (_label, cells), nrows in zip(bands, band_rows):
        band_tops.append(y)
        for ci, (pid, counts) in enumerate(cells):
            cy = y + head_h + (ci // cols) * cell_h + cell_h * 0.53
            cx = pad_l + (ci % cols) * cell_w + cell_w / 2
            centres.append((cx, cy, pid, counts))
            _fills(fd, cx, cy, r)
        y += head_h + nrows * cell_h
    img = Image.alpha_composite(img, fills).convert("RGB")

    d = ImageDraw.Draw(img)
    f_cell = _font(15 * scale, bold=True)
    f_pct = _font(14 * scale, bold=True)
    for cx, cy, pid, counts in centres:
        _outlines(d, cx, cy, r, 2 * scale)
        _region_labels(d, cx, cy, r, counts, f_pct)
        d.text((cx, cy - cell_h * 0.47), f"{cell_prefix}{pid} — {sum(counts.values())} claims",
               font=f_cell, fill=INK, anchor="mm")

    for (label, cells), band_top in zip(bands, band_tops):
        y = band_top + head_h * 0.45
        d.text((pad_l, y), f"{label}  ({len(cells)} {unit})",
               font=_font(21 * scale, bold=True), fill=INK, anchor="lm")
        d.line([(pad_l, y + 14 * scale), (w - pad_r, y + 14 * scale)],
               fill="#e3e2dd", width=1 * scale)

    d.text((pad_l, 34 * scale), title, font=_font(27 * scale, bold=True), fill=INK, anchor="lm")
    d.text((pad_l, 62 * scale), subtitle, font=_font(15 * scale), fill=INK_MUTED, anchor="lm")
    _legend(d, pad_l, 86 * scale, 16 * scale, 32 * scale)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((w // scale, h // scale), Image.LANCZOS).save(path)
    return True


# --------------------------------------------------------------------------
# pairwise (2-set) Venns and the dumbbell — used by claim_topics.py
# --------------------------------------------------------------------------
# Five sources cannot each hold a hue: no 5-hue set clears the validator's all-pairs
# floors (red/orange ΔE 5.6 CVD, yellow/orange 13.7 normal-vision, and so on — the
# documented three-slot cap for all-pairs forms). A pair cell only ever shows two sets
# at once, so hue encodes *position* — left, right — and the set names are direct
# labels under each circle. Identity is carried by the label, never by colour alone.
PAIR_LEFT, PAIR_RIGHT = "#2a78d6", "#eb6834"   # slots 1 and 2, validated together


def render_pair_grid(bands: Sequence[tuple[str, Sequence[tuple[str, str, tuple[int, int, int]]]]],
                     path: Path, scale: int = 2, wrap: int | None = None,
                     title: str = "", subtitle: str = "") -> bool:
    """Grid of 2-set Venns. Each cell is (left name, right name, (a_only, both, b_only))."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        logger.warning("Pillow not installed, skipping the pair grid")
        return False

    cols = wrap or max((len(cells) for _, cells in bands), default=0)
    if not cols:
        return False
    band_rows = [max(1, -(-len(cells) // cols)) for _, cells in bands]

    cell_w, cell_h = 330 * scale, 250 * scale
    head_h, pad_l, pad_r = 40 * scale, 34 * scale, 34 * scale
    top = 92 * scale
    w = pad_l + cols * cell_w + pad_r
    h = top + sum(head_h + n * cell_h for n in band_rows) + 24 * scale
    r, dx = 78 * scale, 48 * scale        # radius and half the centre separation

    img = Image.new("RGBA", (w, h), SURFACE)
    fills = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fills)
    placed, band_tops, y = [], [], top
    for (_label, cells), nrows in zip(bands, band_rows):
        band_tops.append(y)
        for ci, cell in enumerate(cells):
            cy = y + head_h + (ci // cols) * cell_h + cell_h * 0.50
            cx = pad_l + (ci % cols) * cell_w + cell_w / 2
            placed.append((cx, cy, cell))
            for sign, hexcol in ((-1, PAIR_LEFT), (1, PAIR_RIGHT)):
                rgb = tuple(int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
                fd.ellipse([cx + sign * dx - r, cy - r, cx + sign * dx + r, cy + r],
                           fill=rgb + (FILL_ALPHA,))
        y += head_h + nrows * cell_h
    img = Image.alpha_composite(img, fills).convert("RGB")

    d = ImageDraw.Draw(img)
    f_pct, f_n = _font(15 * scale, bold=True), _font(12 * scale)
    f_name, f_title = _font(14 * scale), _font(15 * scale, bold=True)
    for cx, cy, (left, right, (a_only, both, b_only)) in placed:
        for sign, hexcol in ((-1, PAIR_LEFT), (1, PAIR_RIGHT)):
            d.ellipse([cx + sign * dx - r, cy - r, cx + sign * dx + r, cy + r],
                      outline=hexcol, width=2 * scale)
        total = a_only + both + b_only or 1
        for x, n in ((cx - dx - 34 * scale, a_only), (cx, both), (cx + dx + 34 * scale, b_only)):
            d.text((x, cy - 8 * scale), f"{100 * n / total:.0f}%", font=f_pct,
                   fill=INK, anchor="mm")
            d.text((x, cy + 10 * scale), str(n), font=f_n, fill=INK_MUTED, anchor="mm")
        d.text((cx, cy - cell_h * 0.43), f"{left} vs {right}", font=f_title,
               fill=INK, anchor="mm")
        d.text((cx - dx, cy + r + 18 * scale), left, font=f_name, fill=INK_MUTED, anchor="mm")
        d.text((cx + dx, cy + r + 18 * scale), right, font=f_name, fill=INK_MUTED, anchor="mm")

    for (label, cells), band_top in zip(bands, band_tops):
        yy = band_top + head_h * 0.45
        d.text((pad_l, yy), label, font=_font(21 * scale, bold=True), fill=INK, anchor="lm")
        d.line([(pad_l, yy + 14 * scale), (w - pad_r, yy + 14 * scale)],
               fill="#e3e2dd", width=1 * scale)

    if title:
        d.text((pad_l, 34 * scale), title, font=_font(27 * scale, bold=True),
               fill=INK, anchor="lm")
    if subtitle:
        d.text((pad_l, 64 * scale), subtitle, font=_font(15 * scale), fill=INK_MUTED, anchor="lm")

    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((w // scale, h // scale), Image.LANCZOS).save(path)
    return True


def render_dumbbell(rows: Sequence[tuple[str, float, float]], path: Path,
                    title: str, subtitle: str, left_name: str, right_name: str,
                    axis_label: str = "%", scale: int = 2, delta_suffix: str = "pp",
                    delta_decimals: int = 0) -> bool:
    """One row per category: two dots joined by a connector, sorted by the caller.

    Before/after per item is the dumbbell's job, and the gap is the message — so the
    dots are not individually labelled (a number on every point is noise); each row
    carries its delta at the right and the exact values live in the accompanying table.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        logger.warning("Pillow not installed, skipping the dumbbell chart")
        return False
    if not rows:
        return False

    gutter, plot_w, right_w = 250 * scale, 620 * scale, 96 * scale
    pad, top, row_h = 30 * scale, 118 * scale, 34 * scale
    w = pad + gutter + plot_w + right_w + pad
    h = top + len(rows) * row_h + 46 * scale
    x0 = pad + gutter

    hi = max(max(a, b) for _, a, b in rows)
    hi = max(10.0, 10 * ((hi + 9.999) // 10))          # round up to a clean decade
    def px(v: float) -> float:
        return x0 + plot_w * (v / hi)

    img = Image.new("RGB", (w, h), SURFACE)
    d = ImageDraw.Draw(img)

    f_ax, f_row, f_delta = _font(13 * scale), _font(15 * scale), _font(13 * scale, bold=True)
    step = 10 if hi <= 60 else 20
    for v in range(0, int(hi) + 1, step):            # recessive grid, labelled once
        d.line([(px(v), top - 14 * scale), (px(v), h - 34 * scale)],
               fill="#eceae4", width=1 * scale)
        d.text((px(v), top - 26 * scale), f"{v}{axis_label}", font=f_ax,
               fill=INK_MUTED, anchor="mm")

    dot = 5 * scale                                   # >= 8px on the downscaled output
    for i, (label, a, b) in enumerate(rows):
        y = top + i * row_h + row_h / 2
        d.text((pad + gutter - 14 * scale, y), label, font=f_row, fill=INK, anchor="rm")
        d.line([(px(a), y), (px(b), y)], fill="#c9c7bf", width=2 * scale)
        for v, hexcol in ((a, PAIR_LEFT), (b, PAIR_RIGHT)):
            d.ellipse([px(v) - dot, y - dot, px(v) + dot, y + dot],
                      fill=hexcol, outline=SURFACE, width=1 * scale)  # 2px surface ring
        d.text((w - pad, y), f"{b - a:+.{delta_decimals}f}{delta_suffix}", font=f_delta,
               fill=INK_MUTED, anchor="rm")

    d.text((pad, 34 * scale), title, font=_font(25 * scale, bold=True), fill=INK, anchor="lm")
    d.text((pad, 62 * scale), subtitle, font=_font(15 * scale), fill=INK_MUTED, anchor="lm")
    lx, ly = pad, 88 * scale
    f_leg = _font(15 * scale)
    for name, hexcol in ((left_name, PAIR_LEFT), (right_name, PAIR_RIGHT)):
        d.ellipse([lx, ly - 6 * scale, lx + 12 * scale, ly + 6 * scale], fill=hexcol)
        lx += 18 * scale
        d.text((lx, ly), name, font=f_leg, fill=INK_MUTED, anchor="lm")
        lx += d.textlength(name, font=f_leg) + 28 * scale
    d.text((w - pad, ly), f"gap ({delta_suffix})", font=f_leg, fill=INK_MUTED, anchor="rm")

    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((w // scale, h // scale), Image.LANCZOS).save(path)
    return True
