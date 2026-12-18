"""Turn a trained network into something you can look at.

Two renderers: a colour frame for the terminal (256-colour blocks, with a plain
ASCII fallback) and a PNG writer built on zlib alone, so the pictures cost
nothing in dependencies.
"""

from __future__ import annotations

import math
import struct
import zlib

from .data import RAMPS

__all__ = [
    "sample_ramp",
    "surface",
    "upscale",
    "draw_point",
    "compose",
    "write_png",
    "render_ansi",
    "render_ascii",
]

VIEW = 1.05  # half-width of the plotted region, in data units
DEFAULT_RAMP = RAMPS["ember"]


def sample_ramp(ramp, t):
    """Pick a colour from a list of stops at position t in [0, 1]."""
    if t <= 0.0:
        return ramp[0]
    if t >= 1.0:
        return ramp[-1]
    pos = t * (len(ramp) - 1)
    i = int(pos)
    f = pos - i
    a, b = ramp[i], ramp[i + 1]
    return (int(a[0] + (b[0] - a[0]) * f),
            int(a[1] + (b[1] - a[1]) * f),
            int(a[2] + (b[2] - a[2]) * f))


def _shade(p):
    """Probability to colour position: smoothstep keeps the ends calm."""
    return p * p * (3.0 - 2.0 * p)


def surface(net, res, ramp=None):
    """Evaluate the network on a res x res grid; return rows of RGB bytes."""
    ramp = ramp or DEFAULT_RAMP
    rows = []
    for j in range(res):
        y = VIEW - 2.0 * VIEW * (j + 0.5) / res
        row = bytearray()
        for i in range(res):
            x = -VIEW + 2.0 * VIEW * (i + 0.5) / res
            row += bytes(sample_ramp(ramp, _shade(net.predict(x, y))))
        rows.append(row)
    return rows


def upscale(rows, size, smooth=True):
    """Resample a square RGB buffer to size x size."""
    src = len(rows)
    if src == size:
        return [bytearray(r) for r in rows]
    if not smooth:
        idx = [min(src - 1, int(i * src / size)) for i in range(size)]
        return [bytearray(b"".join(rows[j][i * 3:i * 3 + 3] for i in idx))
                for j in idx]
    scale = (src - 1) / (size - 1) if size > 1 else 0.0
    out = []
    for j in range(size):
        fy = j * scale
        y0 = min(src - 1, int(fy))
        y1 = min(src - 1, y0 + 1)
        ty = fy - y0
        top, bottom = rows[y0], rows[y1]
        row = bytearray()
        for i in range(size):
            fx = i * scale
            x0 = min(src - 1, int(fx))
            x1 = min(src - 1, x0 + 1)
            tx = fx - x0
            for c in range(3):
                a = top[x0 * 3 + c] + (top[x1 * 3 + c] - top[x0 * 3 + c]) * tx
                b = bottom[x0 * 3 + c] + (bottom[x1 * 3 + c] - bottom[x0 * 3 + c]) * tx
                row.append(int(a + (b - a) * ty))
        out.append(row)
    return out


def draw_point(rows, width, height, cx, cy, radius, fill, ring):
    """Draw one training point as a filled disc with a contrasting ring."""
    for py in range(max(0, cy - radius - 1), min(height, cy + radius + 2)):
        for px in range(max(0, cx - radius - 1), min(width, cx + radius + 2)):
            d = math.hypot(px - cx, py - cy)
            if d <= radius:
                colour = fill
            elif d <= radius + 1:
                colour = ring
            else:
                continue
            off = px * 3
            rows[py][off:off + 3] = bytes(colour)


def compose(net, points, labels, size=512, res=96, ramp=None, smooth=True,
            radius=3):
    """A finished picture: decision surface plus the training points on top."""
    rows = upscale(surface(net, res, ramp), size, smooth=smooth)
    for (x, y), label in zip(points, labels):
        px = int((x + VIEW) / (2.0 * VIEW) * size)
        py = int((VIEW - y) / (2.0 * VIEW) * size)
        if label:
            draw_point(rows, size, size, px, py, radius, (12, 12, 18), (250, 250, 250))
        else:
            draw_point(rows, size, size, px, py, radius, (250, 250, 250), (12, 12, 18))
    return rows


def write_png(path, width, height, rows):
    """Write an 8-bit RGB PNG. Returns the file size in bytes."""
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter type 0 (None)
        raw += row

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    blob = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(blob)
    return len(blob)


def xterm(rgb):
    """Nearest colour in the xterm 6x6x6 cube."""
    def axis(v):
        if v < 48:
            return 0
        if v < 114:
            return 1
        return (v - 35) // 40

    return 16 + 36 * axis(rgb[0]) + 6 * axis(rgb[1]) + axis(rgb[2])


RAMP_CHARS = " .:-=+*#%@"


def _point_cells(points, labels, cols, rows):
    """Map training points onto half-cell positions for the terminal frame."""
    cells = {}
    for (x, y), label in zip(points, labels):
        i = int((x + VIEW) / (2.0 * VIEW) * cols)
        half = int((VIEW - y) / (2.0 * VIEW) * (2 * rows))
        if 0 <= i < cols and 0 <= half < 2 * rows:
            cells[(i, half)] = (250, 250, 250) if not label else (18, 18, 24)
    return cells


def render_ansi(net, cols=52, rows=24, ramp=None, ascii_mode=False,
                points=None, labels=None):
    """One frame as a block of terminal text.

    Colour mode paints each character cell with two samples using the upper
    half block, so a 52x24 character frame shows a 52x48 grid and the square
    field stays square on screen instead of being squashed. Pass the training
    points to have them dotted in over the field.
    """
    ramp = ramp or DEFAULT_RAMP
    lines = []
    if ascii_mode:
        marks = {}
        if points is not None and labels is not None:
            for (i, half), colour in _point_cells(points, labels, cols, rows).items():
                marks[(i, half)] = "o" if colour[0] > 128 else "x"
        for j in range(rows):
            y = VIEW - 2.0 * VIEW * (j + 0.5) / rows
            line = []
            for i in range(cols):
                if (i, 2 * j) in marks:
                    line.append(marks[(i, 2 * j)])
                    continue
                x = -VIEW + 2.0 * VIEW * (i + 0.5) / cols
                p = net.predict(x, y)
                line.append(RAMP_CHARS[min(len(RAMP_CHARS) - 1,
                                           int(p * len(RAMP_CHARS)))])
            lines.append("".join(line))
        return "\n".join(lines)

    dots = {}
    if points is not None and labels is not None:
        dots = _point_cells(points, labels, cols, rows)
    for j in range(rows):
        y_top = VIEW - 2.0 * VIEW * (2 * j + 0.5) / (2 * rows)
        y_bottom = VIEW - 2.0 * VIEW * (2 * j + 1.5) / (2 * rows)
        cells = []
        for i in range(cols):
            x = -VIEW + 2.0 * VIEW * (i + 0.5) / cols
            top = dots.get((i, 2 * j)) or sample_ramp(ramp, _shade(net.predict(x, y_top)))
            bottom = dots.get((i, 2 * j + 1)) or sample_ramp(
                ramp, _shade(net.predict(x, y_bottom)))
            cells.append("\x1b[38;5;%d;48;5;%dm\u2580" % (xterm(top), xterm(bottom)))
        lines.append("".join(cells) + "\x1b[0m")
    return "\n".join(lines)


def render_ascii(net, cols=52, rows=24):
    return render_ansi(net, cols=cols, rows=rows, ascii_mode=True)
