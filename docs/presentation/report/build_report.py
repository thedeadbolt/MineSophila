# Inline SVG markup uses long attributes and typographic symbols in figure labels.
# ruff: noqa: E501, RUF001
"""Build the two-page course report: prepare figures, then render report.html to PDF.

Usage (from the repository root):
    python docs/presentation/report/build_report.py
Needs Pillow and WeasyPrint (`weasyprint` on PATH).
"""

import itertools
import math
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DECK = HERE.parent / "deck" / "public" / "assets"
OUT = HERE / "assets"


def scene() -> None:
    Image.open(DECK / "world-level-3.webp").convert("RGB").save(OUT / "scene.png")


def panorama_and_mask() -> None:
    premise = Image.open(DECK / "level4-premise-s000015-c00-f000.png").convert("RGB")
    mask = Image.open(DECK / "level4-honey-mask-s000015-c00-f000.png").getchannel("A")
    left, top, right, bottom = mask.getbbox()
    cx, cy = (left + right) / 2, (top + bottom) / 2

    small = premise.resize((1240, 640), Image.LANCZOS)
    draw = ImageDraw.Draw(small)
    r = 26
    draw.ellipse((cx / 2 - r, cy / 2 - r, cx / 2 + r, cy / 2 + r), outline=(255, 196, 53), width=5)
    small.save(OUT / "panorama.png")

    pad = 70
    box = (int(cx - pad), int(cy - pad), int(cx + pad), int(cy + pad))
    crop = premise.crop(box).convert("RGBA")
    overlay = Image.new("RGBA", crop.size, (255, 196, 53, 0))
    overlay.putalpha(mask.crop(box).point(lambda a: 170 if a else 0))
    Image.alpha_composite(crop, overlay).convert("RGB").resize((280, 280), Image.NEAREST).save(
        OUT / "mask.png"
    )


def eye_images() -> None:
    lattice = Image.open(DECK / "fly-view-s000015-linear-rgb.png").convert("RGB")
    lattice.resize((1260, 468), Image.LANCZOS).save(OUT / "lattice.png")
    raster = Image.open(DECK / "level4-receptor-raster.png").convert("RGB")
    raster.resize((512, 256), Image.NEAREST).save(OUT / "raster.png")


def saliency() -> None:
    for name in ("eye", "cnn", "connectome"):
        shutil.copy(DECK / "saliency" / f"l1-frame-{name}.png", OUT / f"saliency-{name}.png")


def mtf_chart() -> None:
    """Gaussian facet blur (FWHM 5 deg) as a low-pass filter against the 5 deg lattice."""
    sigma = 5.0 / (2 * math.sqrt(2 * math.log(2)))
    w, h = 340, 170
    x0, y0, x1, y1 = 40, 14, 330, 136
    fmax = 0.3

    def px(f: float) -> float:
        return x0 + (x1 - x0) * f / fmax

    def py(v: float) -> float:
        return y1 - (y1 - y0) * v

    def gain(f: float) -> float:
        return math.exp(-2 * math.pi**2 * sigma**2 * f**2)

    curve = " ".join(
        f"{'M' if i == 0 else 'L'}{px(f):.1f},{py(gain(f)):.1f}"
        for i, f in enumerate(k * fmax / 120 for k in range(121))
    )
    fn, fs = 0.1, 0.2
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Noto Sans" font-size="9">
  <rect x="{px(fn):.1f}" y="{y0}" width="{px(fmax) - px(fn):.1f}" height="{y1 - y0}" fill="#f3e3e0"/>
  <text x="{px(0.2):.1f}" y="{y0 + 12}" fill="#a0463a" text-anchor="middle">above Nyquist: would alias</text>
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#555"/>
  <line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#555"/>
  <text x="{x0 - 5}" y="{py(1) + 3:.1f}" text-anchor="end" fill="#555">1</text>
  <text x="{x0 - 5}" y="{py(0.5) + 3:.1f}" text-anchor="end" fill="#555">0.5</text>
  <text x="{x0 - 5}" y="{py(0) + 3:.1f}" text-anchor="end" fill="#555">0</text>
  <line x1="{x0}" y1="{py(0.5):.1f}" x2="{x1}" y2="{py(0.5):.1f}" stroke="#ddd" stroke-dasharray="2 3"/>
  <line x1="{px(fn):.1f}" y1="{y0}" x2="{px(fn):.1f}" y2="{y1}" stroke="#a0463a" stroke-dasharray="3 2"/>
  <line x1="{px(fs):.1f}" y1="{y0}" x2="{px(fs):.1f}" y2="{y1}" stroke="#777" stroke-dasharray="3 2"/>
  <path d="{curve}" fill="none" stroke="#2f6f8f" stroke-width="2.2"/>
  <circle cx="{px(fn):.1f}" cy="{py(gain(fn)):.1f}" r="3" fill="#2f6f8f"/>
  <text x="{px(fn) + 5:.1f}" y="{py(gain(fn)) - 4:.1f}" fill="#2f6f8f">{gain(fn):.2f}</text>
  <circle cx="{px(fs):.1f}" cy="{py(gain(fs)):.1f}" r="3" fill="#2f6f8f"/>
  <text x="{px(fs) + 5:.1f}" y="{py(gain(fs)) - 5:.1f}" fill="#2f6f8f">{gain(fs):.2f}</text>
  <text x="{px(0.004):.1f}" y="{py(0.3):.1f}" fill="#2f6f8f">5° Gaussian blur</text>
  <text x="{px(fn):.1f}" y="{y1 + 11}" text-anchor="middle" fill="#a0463a">Nyquist 0.1</text>
  <text x="{px(fs):.1f}" y="{y1 + 11}" text-anchor="middle" fill="#555">sampling 0.2</text>
  <text x="{x0}" y="{y1 + 11}" text-anchor="middle" fill="#555">0</text>
  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 26}" text-anchor="middle" fill="#333">pattern frequency (cycles per degree) · height = contrast kept</text>
</svg>
"""
    (OUT / "mtf.svg").write_text(svg)


INK, SOFT, RULE = "#1d2321", "#6b746f", "#d9d6cc"
EYE, CNN, BRAIN, RUST = "#b7791f", "#2f6f8f", "#6b4c9a", "#a0463a"


def _style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Noto Sans",
            "font.size": 8,
            "axes.edgecolor": SOFT,
            "axes.labelcolor": INK,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
        }
    )


def gamma_chart() -> None:
    _style()
    import matplotlib.pyplot as plt
    import numpy as np

    c = np.linspace(0, 1, 200)
    light = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    fig, ax = plt.subplots(figsize=(2.2, 1.6))
    ax.plot(c, c, "--", color=RULE, lw=1)
    ax.plot(c, light, color=EYE, lw=2)
    ax.plot([0.5, 0.5, 0], [0, 0.214, 0.214], ":", color=INK, lw=0.8)
    ax.plot(0.5, 0.214, "o", color=EYE, ms=4)
    ax.annotate("0.50 → 0.214", (0.5, 0.214), (0.55, 0.08), fontsize=7.5, color=INK)
    ax.set_xlabel("stored sRGB value")
    ax.set_ylabel("light intensity")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "gamma.svg")
    plt.close(fig)


def learning_chart() -> None:
    _style()
    import json

    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(
        (DECK.parent.parent / "figure-data" / "tp7-learning-curves.json").read_text()
    )["l1"]
    sizes = np.array(data["sizes"], float)
    metric = data["by_metric"]["detection_error"]
    mean, sd = np.array(metric["mean"]) * 100, np.array(metric["sd"]) * 100
    fit = metric["fit"]
    xs = np.geomspace(20, 420, 100)
    fig, ax = plt.subplots(figsize=(2.5, 1.35))
    ax.plot(xs, 100 * (fit["a"] * xs ** -fit["b"] + fit["floor"]), color=CNN, lw=1, alpha=0.5)
    ax.errorbar(sizes, mean, sd, fmt="o", color=CNN, ms=3.5, capsize=2, lw=1)
    x2 = 2 * sizes[-1]
    y2 = 100 * (fit["a"] * x2 ** -fit["b"] + fit["floor"])
    ax.plot(x2, y2, "o", mfc="white", color=CNN, ms=4)
    ax.annotate("doubling gains\n< 1 point: stop", (x2, y2), (95, 8), fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400])
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_xlabel("training scenes (level 1)")
    ax.set_ylabel("missed honey (%)")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "learning.svg")
    plt.close(fig)


def floor_chart() -> None:
    _style()
    import json

    import matplotlib.pyplot as plt

    data = json.loads((DECK.parent.parent / "figure-data" / "benchmarks.json").read_text())[
        "floorsByLevel"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.55), sharey=True)
    for ax, level in zip(axes, ("1", "3"), strict=False):
        rows = [r for r in data[level]["connectome"] if r["detection"] is not None]
        xs = range(len(rows))
        ax.plot(
            xs,
            [r["detection"] for r in rows],
            "-o",
            color=BRAIN,
            ms=3,
            lw=1.4,
            label="honey in view",
        )
        alarms = [
            (x, r["falseAlarms"])
            for x, r in zip(xs, rows, strict=False)
            if r["falseAlarms"] is not None
        ]
        ax.plot(
            [a for a, _ in alarms],
            [b for _, b in alarms],
            "--o",
            color=EYE,
            ms=3,
            lw=1.2,
            mfc="white",
            label="no honey in view",
        )
        for x, r in zip(xs, rows, strict=False):
            ax.plot(
                x,
                -0.16,
                "s",
                ms=6,
                clip_on=False,
                transform=ax.get_xaxis_transform(),
                color=[v / 255 for v in r["centroid"]],
                mec=SOFT,
                mew=0.4,
            )
        ax.set_xticks([])
        ax.set_ylim(-3, 104)
        ax.set_title(f"Level {level}", loc="left")
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100%"])
    axes[0].set_ylabel("says “honey”")
    fig.suptitle(
        "On the darkest floor it says “honey” every time, honey or not",
        fontsize=7.4,
        color=RUST,
        x=0.02,
        ha="left",
        y=1.0,
    )
    axes[1].legend(fontsize=6.3, frameon=False, loc="lower right", handlelength=1.6)
    fig.text(0.55, 0.02, "floor colour, dark → bright", ha="center", fontsize=7, color=SOFT)
    fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 0.94))
    fig.savefig(OUT / "floor.svg")
    plt.close(fig)


def brain_crop() -> None:
    im = Image.open(DECK / "malecns-frontal.webp").convert("RGBA")
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.42))).save(OUT / "brain.png")


def cube_net() -> None:
    net = Image.open(DECK / "world-cube-illustration.webp").convert("RGBA")
    tile = net.width // 4  # 4 x 3 cube net; only the middle row and the second column hold faces
    for row in (0, 2):
        for col in (0, 2, 3):
            net.paste((0, 0, 0, 0), (col * tile, row * tile, (col + 1) * tile, (row + 1) * tile))
    net.save(OUT / "cube.png")
    shutil.copy(DECK / "pigment-remap.png", OUT / "pigment.png")


# ---------------------------------------------------------------- figures added after the visual review
FONT_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"


def face_labels() -> None:
    """Label the cube faces on the net and the same faces along the panorama."""
    from PIL import ImageFont

    font = ImageFont.truetype(FONT_BOLD, 44)
    net = Image.open(OUT / "cube.png").convert("RGBA")
    tile = net.width // 4
    draw = ImageDraw.Draw(net)
    for name, col, row in (
        ("U", 1, 0),
        ("L", 0, 1),
        ("F", 1, 1),
        ("R", 2, 1),
        ("B", 3, 1),
        ("D", 1, 2),
    ):
        x, y = col * tile + 14, row * tile + 8
        draw.text(
            (x, y), name, font=font, fill=(255, 255, 255), stroke_width=4, stroke_fill=(29, 35, 33)
        )
    net.save(OUT / "cube.png")

    font = ImageFont.truetype(FONT_BOLD, 96)
    pano = Image.open(OUT / "panorama.png").convert("RGB")
    w, h = pano.size
    draw = ImageDraw.Draw(pano)

    def x_of(lon: float) -> float:
        return (lon + 155) / 310 * w

    for lon in (-135, -45, 45, 135):
        draw.line([(x_of(lon), 0), (x_of(lon), h)], fill=(255, 255, 255), width=5)
    for name, lon in (("B", -145), ("L", -90), ("F", 0), ("R", 90), ("B", 145)):
        box = draw.textbbox((0, 0), name, font=font)
        draw.text(
            (x_of(lon) - (box[2] - box[0]) / 2, 14),
            name,
            font=font,
            fill=(255, 255, 255),
            stroke_width=7,
            stroke_fill=(29, 35, 33),
        )
    pano.save(OUT / "panorama-faces.png")


def gamma_swatches() -> None:
    """Half black, half white pixels, and what each kind of average gives."""
    import numpy as np

    n = 48
    yy, xx = np.mgrid[0:n, 0:n]
    checker = (((xx // 2) + (yy // 2)) % 2 * 255).astype("uint8")
    Image.fromarray(checker, "L").save(OUT / "checker.png")


def aliasing_chart() -> None:
    """Textbook aliasing demo at the eye's own numbers: 7° stripes, samples every 5°."""
    _style()
    import matplotlib.pyplot as plt
    import numpy as np

    period, spacing, fwhm = 7.0, 5.0, 5.0
    sigma = fwhm / 2.3548
    x = np.linspace(0, 70, 1400)
    signal = 0.5 + 0.5 * np.cos(2 * np.pi * x / period)
    centres = np.arange(spacing / 2, 70, spacing)
    point = 0.5 + 0.5 * np.cos(2 * np.pi * centres / period)
    gain = np.exp(-2 * np.pi**2 * sigma**2 / period**2)
    blurred = 0.5 + 0.5 * gain * np.cos(2 * np.pi * centres / period)

    fig, axes = plt.subplots(3, 1, figsize=(3.05, 1.75), sharex=True)
    rows = (
        (signal[None, :], (0, 70), "the pattern: 7° stripes", "finer than the eye’s 10° limit"),
        (point[None, :], (0, 70), "sampled every 5°, no blur", "false wide stripes: aliasing"),
        (blurred[None, :], (0, 70), "5° blur, then sampled", "plain grey: honest “too fine”"),
    )
    for ax, (img, ext, title, note) in zip(axes, rows, strict=False):
        ax.imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto",
            extent=(*ext, 0, 1),
            interpolation="nearest",
        )
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.text(0, 1.12, title, transform=ax.transAxes, fontsize=7, weight="bold", color=INK)
        ax.text(
            1,
            1.12,
            note,
            transform=ax.transAxes,
            fontsize=6.6,
            color=RUST if "alias" in note else SOFT,
            ha="right",
        )
    for c in centres:
        axes[0].plot([c, c], [-0.25, -0.05], color=RUST, lw=0.8, clip_on=False)
    axes[-1].set_xticks([2.5, 35, 67.5])
    axes[-1].set_xticklabels(["0°", "35°", "70°"])
    axes[-1].tick_params(length=0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.12, hspace=0.95)
    fig.savefig(OUT / "aliasing.svg")
    plt.close(fig)


def colour_chart() -> None:
    """Compare the physical and remapped pigments against the same RGB primaries."""
    _style()
    import matplotlib.pyplot as plt
    import numpy as np

    from fly_vision.config import FWHM_PER_SIGMA
    from fly_vision.spectral import (
        RHODOPSIN_PEAKS_NM,
        SPECTRAL_MODES,
        PrimaryConfig,
        govardovskii_a1,
    )

    wl = np.arange(300, 701, dtype=float)
    prim = PrimaryConfig()
    pigment_colours = {
        "Rh1": "#666d68",
        "Rh3": "#9d81c7",
        "Rh4": BRAIN,
        "Rh5": CNN,
        "Rh6": "#36805a",
    }
    panels = (("physical", "Physical pigments"), ("remapped", "Visible remap"))
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.23), sharex=True, sharey=True)
    for ax, (mode, title) in zip(axes, panels, strict=True):
        for band, peak, fwhm, colour in zip(
            prim.names, prim.peaks_nm, prim.fwhm_nm, (RUST, "#36805a", CNN), strict=True
        ):
            sigma = fwhm / FWHM_PER_SIGMA
            profile = np.exp(-0.5 * ((wl - peak) / sigma) ** 2)
            ax.fill_between(wl, profile, color=colour, lw=0, alpha=0.21)
            ax.text(peak, 0.04, band, color=colour, ha="center", fontsize=5.8)

        source = SPECTRAL_MODES[mode].source_wavelength(wl)
        for name, colour in pigment_colours.items():
            peak = RHODOPSIN_PEAKS_NM[name]
            curve = govardovskii_a1(peak, source)
            ax.plot(wl, curve, color=colour, lw=1.5 if name == "Rh4" else 0.65)

        rh4_peak = np.interp(RHODOPSIN_PEAKS_NM["Rh4"], source, wl)
        ax.text(
            rh4_peak,
            1.10,
            f"Rh4 · {rh4_peak:.0f} nm",
            color=BRAIN,
            ha="center",
            fontsize=6.4,
            fontweight="bold",
        )
        ax.set(title=title, xlim=(300, 700), ylim=(0, 1.28), yticks=[])
        ax.set_xticks([300, 400, 500, 600, 700])
        ax.tick_params(axis="x", labelsize=5.8, length=2, pad=1.2)
        ax.spines["left"].set_visible(False)

    fig.supxlabel("Wavelength (nm)", y=0.02, fontsize=6.3, color=SOFT)
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.21, top=0.85, wspace=0.19)
    output = OUT / "colour.svg"
    with plt.rc_context({"svg.hashsalt": "minesophila-colour"}):
        fig.savefig(output, metadata={"Date": None})
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(fig)


def mask_panels() -> None:
    """RGB crop and the visible-honey mask as separate panels, the synthetic-data paper layout."""
    premise = Image.open(DECK / "level4-premise-s000015-c00-f000.png").convert("RGB")
    mask = Image.open(DECK / "level4-honey-mask-s000015-c00-f000.png").getchannel("A")
    left, top, right, bottom = mask.getbbox()
    cx, cy, pad = (left + right) / 2, (top + bottom) / 2, 70
    box = (int(cx - pad), int(cy - pad), int(cx + pad), int(cy + pad))
    premise.crop(box).resize((280, 280), Image.NEAREST).save(OUT / "mask-rgb.png")
    m = mask.crop(box).point(lambda a: 255 if a else 0).convert("RGB")
    m.resize((280, 280), Image.NEAREST).save(OUT / "mask-visible.png")


def columns_diagram() -> None:
    """Same small circuit behind every facet; one learned gain per cell-type pair, shared."""
    import math

    cols, x0, dx = 4, 12, 30
    marker = (
        '<marker id="{id}" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4.5" markerHeight="4.5" '
        'orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{c}"/></marker>'
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 172 104" font-family="Noto Sans" font-size="8.5">',
        "<defs>" + marker.format(id="aR", c=BRAIN) + marker.format(id="aL", c=CNN) + "</defs>",
    ]
    types = (("R", EYE, 30), ("L", BRAIN, 57), ("M", CNN, 84))
    for i in range(cols):
        x = x0 + i * dx
        pts = " ".join(
            f"{x + 8 * math.cos(k * math.pi / 3 + math.pi / 6):.1f},{11 + 8 * math.sin(k * math.pi / 3 + math.pi / 6):.1f}"
            for k in range(6)
        )
        parts.append(f'<polygon points="{pts}" fill="#fbf3e4" stroke="{EYE}" stroke-width="0.8"/>')
        parts.append(
            f'<line x1="{x}" y1="19" x2="{x}" y2="24" stroke="{SOFT}" stroke-width="0.7"/>'
        )
        for (name, _, y), (_, _, y2) in itertools.pairwise(types):
            colour, mid = (BRAIN, "aR") if name == "R" else (CNN, "aL")
            parts.append(
                f'<line x1="{x}" y1="{y + 6}" x2="{x}" y2="{y2 - 7}" stroke="{colour}" stroke-width="1.8" marker-end="url(#{mid})"/>'
            )
        for name, colour, y in types:
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="6" fill="white" stroke="{colour}" stroke-width="1.2"/>'
            )
            parts.append(
                f'<text x="{x}" y="{y + 3}" text-anchor="middle" fill="{colour}" font-weight="700" font-size="7.5">{name}</text>'
            )
        if i < cols - 1:
            parts.append(
                f'<line x1="{x + 6}" y1="84" x2="{x + dx - 6}" y2="84" stroke="{SOFT}" stroke-width="0.6" stroke-dasharray="1.5 1.5"/>'
            )
    tx = x0 + cols * dx - 10
    parts.append(f'<text x="{tx}" y="14" fill="{SOFT}">a facet each</text>')
    parts.append(
        f'<text x="{tx}" y="44" fill="{BRAIN}" font-weight="700">gain 1</text><text x="{tx}" y="54" fill="{SOFT}">shared</text>'
    )
    parts.append(
        f'<text x="{tx}" y="71" fill="{CNN}" font-weight="700">gain 2</text><text x="{tx}" y="81" fill="{SOFT}">shared</text>'
    )
    parts.append(
        f'<text x="{x0 - 6}" y="102" fill="{SOFT}" font-size="7.5">R receptor · L lamina · M medulla</text>'
    )
    parts.append("</svg>")
    (OUT / "columns.svg").write_text("\n".join(parts))


def split_diagram() -> None:
    """Random frame split leaks near-twins into the test set; a scene split does not."""
    scenes = ("#c9b27c", "#9fb8a8", "#b7a3cc", "#c7a39b")
    n_per, w, gap = 4, 6.4, 3
    test_random = {1, 6, 10, 13}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 116 82" font-family="Noto Sans" font-size="7">'
    ]
    for row, (label, note, colour, test) in enumerate(
        (
            ("By frame", "leaks", RUST, test_random),
            ("By scene", "clean", CNN, set(range(12, 16))),
        )
    ):
        y = 9 + row * 33
        parts.append(f'<text x="0" y="{y}" font-weight="700" fill="{INK}">{label}</text>')
        parts.append(
            f'<text x="116" y="{y}" text-anchor="end" font-weight="700" fill="{colour}">{note}</text>'
        )
        for i in range(16):
            x = (i // n_per) * gap + i * w
            parts.append(
                f'<rect x="{x:.1f}" y="{y + 4}" width="{w - 1.2:.1f}" height="11" rx="1" fill="{scenes[i // n_per]}"/>'
            )
            bar = INK if i in test else "#8fb3c4"
            parts.append(
                f'<rect x="{x:.1f}" y="{y + 17}" width="{w - 1.2:.1f}" height="3.5" fill="{bar}"/>'
            )
    parts.append(
        f'<rect x="0" y="74" width="7" height="3.5" fill="#8fb3c4"/><text x="9" y="78" fill="{SOFT}">train</text>'
        f'<rect x="32" y="74" width="7" height="3.5" fill="{INK}"/><text x="41" y="78" fill="{SOFT}">test</text>'
        f'<text x="116" y="78" text-anchor="end" fill="{SOFT}">colour = scene</text>'
    )
    parts.append("</svg>")
    (OUT / "split.svg").write_text("\n".join(parts))


def training_diagram() -> None:
    """Forward pass along the top, gradients flowing back underneath."""
    boxes = (
        ("64 frames", EYE, "#fbf3e4"),
        ("network", CNN, "#e9f2f6"),
        ("outputs", CNN, "#e9f2f6"),
        ("loss", INK, "#f6f5f1"),
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 250 62" font-family="Noto Sans" font-size="7.2">',
        f'<defs><marker id="f" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{SOFT}"/></marker>'
        f'<marker id="g" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{RUST}"/></marker></defs>',
    ]
    xs = [0, 64, 128, 192]
    for (name, stroke, fill), x in zip(boxes, xs, strict=False):
        parts.append(
            f'<rect x="{x}" y="4" width="52" height="17" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="0.8"/>'
        )
        parts.append(f'<text x="{x + 26}" y="15.5" text-anchor="middle" fill="{INK}">{name}</text>')
    for x in xs[:-1]:
        parts.append(
            f'<line x1="{x + 53}" y1="12.5" x2="{x + 63}" y2="12.5" stroke="{SOFT}" stroke-width="0.9" marker-end="url(#f)"/>'
        )
    parts.append(f'<text x="0" y="31" fill="{SOFT}" font-size="6.4">forward: predict</text>')
    parts.append(
        f'<path d="M218,22 V40 H90 V23.5" fill="none" stroke="{RUST}" stroke-width="1.2" marker-end="url(#g)"/>'
    )
    parts.append(
        f'<text x="154" y="50" text-anchor="middle" fill="{RUST}" font-size="6.6">backward: gradients by the chain rule</text>'
    )
    parts.append(
        f'<text x="90" y="59" text-anchor="middle" fill="{CNN}" font-size="6.6">Adam updates the weights</text>'
    )
    parts.append("</svg>")
    (OUT / "training.svg").write_text("\n".join(parts))


def cnn_diagram() -> None:
    """Net2Vis-style: block height = image size, block width = number of filters."""
    layers = (
        ("input", 64, 128, 3, "#f6f5f1", SOFT),
        ("conv", 32, 64, 16, "#e9f2f6", CNN),
        ("conv", 16, 32, 32, "#e9f2f6", CNN),
        ("conv", 8, 16, 64, "#e9f2f6", CNN),
        ("conv", 4, 8, 64, "#e9f2f6", CNN),
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 250 74" font-family="Noto Sans" font-size="6.6">',
        f'<defs><marker id="c" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{SOFT}"/></marker></defs>',
    ]
    x, mid = 0, 30
    for _name, rows, colsz, ch, fill, stroke in layers:
        h = 6 + rows * 0.72
        w = 4 + ch * 0.32
        slot = max(w, 24)
        bx = x + (slot - w) / 2
        parts.append(
            f'<rect x="{bx:.1f}" y="{mid - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="1" fill="{fill}" stroke="{stroke}" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{x + slot / 2:.1f}" y="66" text-anchor="middle" fill="{INK}">{rows}×{colsz}</text>'
        )
        parts.append(
            f'<text x="{x + slot / 2:.1f}" y="73" text-anchor="middle" fill="{SOFT}">{ch} ch</text>'
        )
        x += slot + 1
        parts.append(
            f'<line x1="{x}" y1="{mid}" x2="{x + 6}" y2="{mid}" stroke="{SOFT}" stroke-width="0.8" marker-end="url(#c)"/>'
        )
        x += 8
    parts.append(
        f'<rect x="{x}" y="{mid - 22}" width="5" height="44" fill="#e9f2f6" stroke="{CNN}" stroke-width="0.8"/>'
    )
    parts.append(
        f'<text x="{x + 2.5}" y="66" text-anchor="middle" fill="{INK}">2,048</text><text x="{x + 2.5}" y="73" text-anchor="middle" fill="{SOFT}">flat</text>'
    )
    x += 9
    parts.append(
        f'<line x1="{x - 3}" y1="{mid}" x2="{x + 5}" y2="{mid}" stroke="{SOFT}" stroke-width="0.8" marker-end="url(#c)"/>'
    )
    x += 9
    parts.append(
        f'<rect x="{x}" y="{mid - 12}" width="5" height="24" fill="#e9f2f6" stroke="{CNN}" stroke-width="0.8"/>'
    )
    parts.append(
        f'<text x="{x + 2.5}" y="66" text-anchor="middle" fill="{INK}">128</text><text x="{x + 2.5}" y="73" text-anchor="middle" fill="{SOFT}">dense</text>'
    )
    x += 9
    parts.append(
        f'<line x1="{x - 3}" y1="{mid}" x2="{x + 5}" y2="{mid}" stroke="{SOFT}" stroke-width="0.8" marker-end="url(#c)"/>'
    )
    x += 9
    for i, label in enumerate(("seen", "direction", "distance", "clearance")):
        y = mid - 21 + i * 11
        parts.append(
            f'<rect x="{x}" y="{y}" width="40" height="9" rx="1.5" fill="#fbf3e4" stroke="{EYE}" stroke-width="0.7"/>'
        )
        parts.append(
            f'<text x="{x + 20}" y="{y + 6.5}" text-anchor="middle" fill="{INK}">{label}</text>'
        )
    parts.append("</svg>")
    (OUT / "cnn.svg").write_text("\n".join(parts))


def facet_chart() -> None:
    """Compound-eye sampling: each facet's 5° Gaussian, facets 5° apart (Δρ ≈ Δφ)."""
    _style()
    import matplotlib.pyplot as plt
    import numpy as np

    sigma = 5.0 / 2.3548
    x = np.linspace(-14, 14, 600)
    fig, ax = plt.subplots(figsize=(3.05, 0.95))
    for _i, c in enumerate(np.arange(-10, 11, 5)):
        y = np.exp(-0.5 * ((x - c) / sigma) ** 2)
        colour = EYE if c == 0 else "#d8c39a"
        ax.fill_between(x, y, color=colour, alpha=0.35 if c == 0 else 0.25, lw=0)
        ax.plot(x, y, color=colour, lw=1.4 if c == 0 else 1)
        ax.plot([c, c], [0, 1], color=SOFT, lw=0.5, ls=":")
    ax.annotate(
        "",
        xy=(5, 1.12),
        xytext=(0, 1.12),
        arrowprops={"arrowstyle": "<->", "color": RUST, "lw": 0.9},
    )
    ax.text(2.5, 1.2, "Δφ = 5° between facets", ha="center", fontsize=6.6, color=RUST)
    ax.annotate(
        "",
        xy=(2.5, 0.42),
        xytext=(-2.5, 0.42),
        arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.9},
    )
    ax.text(0, 0.22, "Δρ = 5°", ha="center", va="center", fontsize=6.6, color=INK, weight="bold")
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xticklabels(["−10°", "−5°", "0°", "5°", "10°"])
    ax.tick_params(labelsize=6.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "facets.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    scene()
    panorama_and_mask()
    eye_images()
    saliency()
    mtf_chart()  # kept for reference; the page now shows aliasing.svg
    gamma_chart()
    learning_chart()
    floor_chart()
    brain_crop()
    cube_net()
    face_labels()
    gamma_swatches()
    aliasing_chart()
    facet_chart()
    colour_chart()
    mask_panels()
    columns_diagram()
    split_diagram()
    training_diagram()
    cnn_diagram()
    subprocess.run(
        ["weasyprint", str(HERE / "report.html"), str(HERE / "minesophila-report.pdf")],
        check=True,
    )
    print(HERE / "minesophila-report.pdf")


if __name__ == "__main__":
    main()
