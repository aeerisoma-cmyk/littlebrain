"""Command line: train a small network and watch it happen."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import __version__
from .data import DATASETS, PALETTES, RAMPS, make_dataset
from .net import MLP
from .render import compose, render_ansi, write_png

BAR = "▁▂▃▄▅▆▇█"


def parse_hidden(text):
    try:
        layers = [int(part) for part in str(text).replace(" ", "").split(",") if part]
    except ValueError:
        raise argparse.ArgumentTypeError("--hidden wants layer sizes like 12,12")
    if not layers or any(h < 1 for h in layers):
        raise argparse.ArgumentTypeError("--hidden wants positive layer sizes")
    return tuple(layers)


def build_parser():
    p = argparse.ArgumentParser(
        prog="littlebrain",
        description="Train a tiny neural network and watch it learn, live in your terminal.",
    )
    p.add_argument("--dataset", default="spiral", choices=DATASETS,
                   help="which problem to learn (default: spiral)")
    p.add_argument("--points", type=int, default=240, help="training points (default: 240)")
    p.add_argument("--hidden", type=parse_hidden, default=(16, 16),
                   help="hidden layer sizes, comma separated (default: 16,16)")
    p.add_argument("--epochs", type=int, default=2000, help="training epochs (default: 2000)")
    p.add_argument("--lr", type=float, default=0.08, help="learning rate (default: 0.08)")
    p.add_argument("--batch", type=int, default=32, help="minibatch size (default: 32)")
    p.add_argument("--noise", type=float, default=0.05, help="label noise in the data (default: 0.05)")
    p.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    p.add_argument("--every", type=int, default=100, help="draw a frame every N epochs (default: 100)")
    p.add_argument("--cols", type=int, default=52, help="terminal frame width in cells (default: 52)")
    p.add_argument("--rows", type=int, default=24, help="terminal frame height in cells (default: 24)")
    p.add_argument("--png", metavar="DIR", help="also write one PNG per frame into DIR")
    p.add_argument("--size", type=int, default=512, help="PNG edge length in pixels (default: 512)")
    p.add_argument("--res", type=int, default=96, help="grid the network is sampled on (default: 96)")
    p.add_argument("--no-animate", action="store_true", help="print only the final frame")
    p.add_argument("--ascii", action="store_true", help="draw with ASCII characters, no colour")
    p.add_argument("--json", action="store_true", help="print a machine-readable summary")
    p.add_argument("--version", action="version", version="littlebrain " + __version__)
    return p


def _header(record, epochs, dataset):
    return ("littlebrain  %s  epoch %d/%d  loss %.3f  accuracy %.1f%%"
            % (dataset, record["epoch"], epochs, record["loss"], record["accuracy"] * 100))


def _spark(values):
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(BAR[int((v - lo) / span * (len(BAR) - 1))] for v in values)


def main(argv=None):
    args = build_parser().parse_args(argv)
    points, labels = make_dataset(args.dataset, n=args.points, seed=args.seed,
                                  noise=args.noise)
    net = MLP(args.hidden, seed=args.seed)
    ramp = RAMPS[PALETTES[args.dataset]]
    animate = not args.no_animate and sys.stdout.isatty()
    ascii_mode = args.ascii or not sys.stdout.isatty() or bool(os.environ.get("NO_COLOR"))
    frames_dir = args.png

    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)

    state = {"lines": 0, "written": 0}

    def draw(record):
        if frames_dir:
            state["written"] += 1
            path = os.path.join(frames_dir, "frame-%04d.png" % state["written"])
            rows = compose(net, points, labels, size=args.size, res=args.res,
                           ramp=ramp)
            write_png(path, args.size, args.size, rows)
        if not animate:
            return
        body = render_ansi(net, cols=args.cols, rows=args.rows, ramp=ramp,
                           ascii_mode=ascii_mode, points=points, labels=labels)
        out = []
        if state["lines"] == 0:
            out.append("\x1b[?25l")  # hide the cursor
        else:
            out.append("\x1b[%dA" % state["lines"])
        out.append(_header(record, args.epochs, args.dataset) + "\n")
        out.append(body + "\n")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        state["lines"] = args.rows + 1

    started = time.time()
    history = net.fit(points, labels, epochs=args.epochs, lr=args.lr,
                      batch=args.batch, seed=args.seed, every=args.every,
                      on_epoch=draw)
    seconds = time.time() - started
    if state["lines"]:
        sys.stdout.write("\x1b[?25h")  # show the cursor again
        sys.stdout.flush()

    final = history[-1] if history else {"epoch": 0, "loss": float("nan"), "accuracy": 0.0}
    summary = {
        "dataset": args.dataset,
        "points": len(points),
        "hidden": list(args.hidden),
        "epochs": final["epoch"],
        "seconds": round(seconds, 2),
        "loss": round(final["loss"], 4),
        "accuracy": round(final["accuracy"], 4),
        "frames": state["written"],
        "frames_dir": frames_dir,
        "history": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
                    for rec in history],
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    if not animate:
        print(render_ansi(net, cols=args.cols, rows=args.rows, ramp=ramp,
                          ascii_mode=ascii_mode, points=points, labels=labels))
    print("")
    print("%s · %d points · %s net · %d epochs in %.1fs"
          % (args.dataset, len(points), "-".join(str(h) for h in args.hidden),
             final["epoch"], seconds))
    print("loss %s  %s → %.3f" % (_spark([r["loss"] for r in history])[:24],
                                  "%.3f" % history[0]["loss"] if history else "-",
                                  final["loss"]))
    print("accuracy %.1f%%" % (final["accuracy"] * 100))
    if state["written"]:
        print("%d frames written to %s (%d px)"
              % (state["written"], frames_dir, args.size))
        print("stitch them into a gif:")
        print("  ffmpeg -framerate 10 -i %s/frame-%%04d.png -vf "
              "'scale=400:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse' "
              "littlebrain.gif" % frames_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
