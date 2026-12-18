"""Tests for littlebrain. Run with:  python -m unittest discover -s tests -v"""

import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
import zlib

from littlebrain import MLP, DATASETS, make_dataset
from littlebrain.cli import main, parse_hidden
from littlebrain.net import bce_loss, sigmoid
from littlebrain.data import RAMPS
from littlebrain.render import (
    compose, draw_point, render_ansi, render_ascii, sample_ramp, surface, upscale,
    write_png, xterm,
)


class DataTests(unittest.TestCase):
    def test_every_dataset_is_balanced_and_inside_the_view(self):
        for name in DATASETS:
            points, labels = make_dataset(name, n=120, seed=3)
            self.assertEqual(len(points), 120, name)
            self.assertEqual(len(labels), 120, name)
            self.assertEqual(set(labels), {0, 1}, name)
            for (x, y) in points:
                self.assertLessEqual(abs(x), 1.15, name)
                self.assertLessEqual(abs(y), 1.15, name)

    def test_datasets_are_deterministic_and_seed_dependent(self):
        a = make_dataset("spiral", n=40, seed=7)
        b = make_dataset("spiral", n=40, seed=7)
        c = make_dataset("spiral", n=40, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_bad_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            make_dataset("nope")
        with self.assertRaises(ValueError):
            make_dataset("xor", n=2)


class NetTests(unittest.TestCase):
    def test_sigmoid_is_stable_at_the_extremes(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertEqual(sigmoid(800), 1.0)
        self.assertEqual(sigmoid(-800), 0.0)

    def test_gradients_match_finite_differences(self):
        net = MLP((5, 4), seed=2)
        x, y, label = 0.3, -0.7, 1
        gw, gb = net.gradients(x, y, label)
        eps = 1e-6
        worst = 0.0
        for layer in range(len(net.weights)):
            for row in range(len(net.weights[layer])):
                for col in range(len(net.weights[layer][row])):
                    original = net.weights[layer][row][col]
                    net.weights[layer][row][col] = original + eps
                    plus = bce_loss(net.predict(x, y), label)
                    net.weights[layer][row][col] = original - eps
                    minus = bce_loss(net.predict(x, y), label)
                    net.weights[layer][row][col] = original
                    numeric = (plus - minus) / (2 * eps)
                    worst = max(worst, abs(numeric - gw[layer][row][col]))
                original = net.biases[layer][row]
                net.biases[layer][row] = original + eps
                plus = bce_loss(net.predict(x, y), label)
                net.biases[layer][row] = original - eps
                minus = bce_loss(net.predict(x, y), label)
                net.biases[layer][row] = original
                numeric = (plus - minus) / (2 * eps)
                worst = max(worst, abs(numeric - gb[layer][row]))
        self.assertLess(worst, 1e-6)

    def test_training_reduces_loss(self):
        points, labels = make_dataset("moons", n=120, seed=1)
        net = MLP((8, 8), seed=1)
        before = net.loss(points, labels)
        net.fit(points, labels, epochs=120, lr=0.08, batch=32, seed=1, every=120)
        self.assertLess(net.loss(points, labels), before)

    def test_xor_is_learned(self):
        points, labels = make_dataset("xor", n=200, seed=1)
        net = MLP((16, 16), seed=1)
        history = net.fit(points, labels, epochs=800, lr=0.08, batch=32, seed=1, every=800)
        self.assertEqual(history[-1]["accuracy"], 1.0)

    def test_predictions_are_probabilities(self):
        net = MLP((4,), seed=0)
        for point in ((0, 0), (1, 1), (-1, 0.5)):
            p = net.predict(*point)
            self.assertGreater(p, 0.0)
            self.assertLess(p, 1.0)

    def test_history_is_well_formed(self):
        points, labels = make_dataset("circles", n=80, seed=2)
        net = MLP((6,), seed=2)
        history = net.fit(points, labels, epochs=50, lr=0.08, batch=16, seed=2, every=10)
        self.assertEqual([r["epoch"] for r in history], [10, 20, 30, 40, 50])
        for record in history:
            self.assertEqual(set(record), {"epoch", "loss", "accuracy"})

    def test_empty_hidden_layers_are_rejected(self):
        with self.assertRaises(ValueError):
            MLP(())
        with self.assertRaises(ValueError):
            MLP((0,))


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.net = MLP((6, 6), seed=3)
        self.points, self.labels = make_dataset("xor", n=40, seed=3)

    def test_surface_shape(self):
        rows = surface(self.net, 12, RAMPS["ember"])
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(rows[0]), 12 * 3)
        for value in rows[0]:
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 255)

    def test_ramp_sampling(self):
        ramp = ((0, 0, 0), (128, 128, 128), (255, 255, 255))
        self.assertEqual(sample_ramp(ramp, 0.0), (0, 0, 0))
        self.assertEqual(sample_ramp(ramp, 1.0), (255, 255, 255))
        self.assertEqual(sample_ramp(ramp, 0.5), (128, 128, 128))
        self.assertEqual(sample_ramp(ramp, -1.0), (0, 0, 0))
        self.assertEqual(sample_ramp(ramp, 2.0), (255, 255, 255))

    def test_upscale_both_modes(self):
        rows = surface(self.net, 8, RAMPS["ember"])
        for smooth in (True, False):
            big = upscale(rows, 24, smooth=smooth)
            self.assertEqual(len(big), 24)
            self.assertEqual(len(big[0]), 24 * 3)
        self.assertEqual(upscale(rows, 8)[0], rows[0])

    def test_png_round_trips(self):
        size = 32
        rows = compose(self.net, self.points, self.labels, size=size, res=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.png")
            written = write_png(path, size, size, rows)
            with open(path, "rb") as fh:
                blob = fh.read()
        self.assertEqual(written, len(blob))
        self.assertTrue(blob.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height, depth, colour_type = struct.unpack(">IIBB", blob[16:26])
        self.assertEqual((width, height, depth, colour_type), (size, size, 8, 2))
        # walk every chunk and check its CRC
        pos, idat = 8, b""
        while pos < len(blob):
            length = struct.unpack(">I", blob[pos:pos + 4])[0]
            tag = blob[pos + 4:pos + 8]
            data = blob[pos + 8:pos + 8 + length]
            crc = struct.unpack(">I", blob[pos + 8 + length:pos + 12 + length])[0]
            self.assertEqual(crc, zlib.crc32(tag + data) & 0xFFFFFFFF, tag)
            if tag == b"IDAT":
                idat += data
            pos += 12 + length
        raw = zlib.decompress(idat)
        self.assertEqual(len(raw), size * (1 + size * 3))
        self.assertTrue(all(raw[row * (1 + size * 3)] == 0 for row in range(size)))

    def test_draw_point_stays_in_bounds(self):
        rows = [bytearray(30 * 3) for _ in range(30)]
        draw_point(rows, 30, 30, 0, 0, 3, (255, 0, 0), (0, 0, 255))
        draw_point(rows, 30, 30, 29, 29, 3, (255, 0, 0), (0, 0, 255))
        self.assertEqual(rows[0][0:3], b"\xff\x00\x00")

    def test_terminal_frames_have_the_right_shape(self):
        coloured = render_ansi(self.net, cols=10, rows=5)
        self.assertEqual(len(coloured.split("\n")), 5)
        self.assertIn("48;5;", coloured)
        self.assertIn("▀", coloured)
        self.assertEqual(coloured.count("▀"), 50)
        dotted = render_ansi(self.net, cols=10, rows=5, points=self.points,
                             labels=self.labels)
        self.assertNotEqual(dotted, coloured)
        plain = render_ascii(self.net, cols=10, rows=5)
        self.assertEqual(len(plain.split("\n")), 5)
        self.assertEqual(len(plain.split("\n")[0]), 10)
        self.assertNotIn("\x1b", plain)

    def test_xterm_indices_are_valid(self):
        for rgb in ((0, 0, 0), (255, 255, 255), (255, 183, 3), (13, 17, 43)):
            index = xterm(rgb)
            self.assertGreaterEqual(index, 16)
            self.assertLessEqual(index, 231)


class CliTests(unittest.TestCase):
    def test_hidden_parser(self):
        self.assertEqual(parse_hidden("16,16"), (16, 16))
        self.assertEqual(parse_hidden("8"), (8,))

    def test_json_run(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--dataset", "xor", "--epochs", "40", "--every", "20",
                         "--points", "80", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["dataset"], "xor")
        self.assertEqual(payload["epochs"], 40)
        self.assertEqual(len(payload["history"]), 2)
        self.assertIn("accuracy", payload)
        self.assertGreater(payload["accuracy"], 0.0)

    def test_png_frames_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(["--dataset", "circles", "--epochs", "30", "--every", "10",
                             "--points", "60", "--png", tmp, "--size", "48", "--res", "8",
                             "--json"])
            self.assertEqual(code, 0)
            frames = sorted(os.listdir(tmp))
            self.assertEqual(frames, ["frame-0001.png", "frame-0002.png", "frame-0003.png"])
            self.assertGreater(os.path.getsize(os.path.join(tmp, frames[0])), 100)

    def test_ascii_run_prints_a_frame_and_a_summary(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--dataset", "rings", "--epochs", "20", "--every", "10",
                         "--points", "40", "--ascii", "--cols", "20", "--rows", "8"])
        text = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("rings · 40 points", text)
        self.assertIn("accuracy", text)
        self.assertNotIn("\x1b", text)


if __name__ == "__main__":
    unittest.main()
