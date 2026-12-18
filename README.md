# littlebrain

**A neural network you can watch learn, live in your terminal.**

Two inputs, two tanh hidden layers, one sigmoid output, and backprop written out by hand. No numpy, no PyTorch, no dependencies at all. It trains on a 2D problem and paints what it has learned as a colour field while you watch.

![A network learning the two-arm spiral](docs/spiral.gif)

2,000 epochs on a 240-point spiral: 4.4 seconds, and 99.2% of the points end up on the right side of the boundary.

## Run it

```bash
git clone https://github.com/aeerisoma-cmyk/littlebrain
cd littlebrain
python3 -m littlebrain
```

Python 3.10 or newer. Nothing to install.

![The terminal view](docs/terminal.png)

```text
spiral · 240 points · 16-16 net · 2000 epochs in 4.4s
loss █▇▇▇▇▇▇▇▆▅▄▃▂▂▁▁▁▁▁▁  0.667 → 0.040
accuracy 99.2%
```

Piped output, `--ascii` or `NO_COLOR` gives characters instead of colour:

```text
$ python3 -m littlebrain --dataset xor --cols 40 --rows 14 --epochs 600
@@@@@@@@@@@@@@@@@@@%*=:.
@@@@@@@@@@@@@@@@@@@%*-.
@@@@@@@@@x@@@@@@@@@#+:
@@@@@@@xxxxx@@@@@@@#-.     oooooo
@@@@@@@@@xx@@@@@@@%+-.
@@@@@@@@@@@@@@@@%#+=:.
###%%%%%%%%%##*+=--::...          ..:--=
::.....        .....::::--=+**###%%%%%%%
                   .:-+#%@@@@@@@@@@@@@@@
                   .-*%@@@@@@@@@@@@@@@@@
       oooo        .=%@@@@@@@xxxxx@@@@@@
         oo        :*%@@@@@xxxxxx@@@@@@@
                  .=*%@@@@@@@@@@@@@@@@@@
                 .-+#%%@@@@@@@@@@@@@@@@@

xor · 240 points · 16-16 net · 600 epochs in 1.3s
loss █▃▂▁▁▁  0.006 → 0.001
accuracy 100.0%
```

## The six problems

| dataset | what it is | after 2,000 epochs |
|---|---|---|
| `xor` | four blobs, opposite corners share a label | 100.0% |
| `circles` | a ring around a disc | 100.0% |
| `moons` | two interleaved half circles | 100.0% |
| `spiral` | two arms turning around each other | 99.2% |
| `rings` | three concentric bands, alternating | 99.2% |
| `checker` | a 4x4 checkerboard | 91.7% |

Those are accuracies on the same 240 points the network trained on, from the runs that produced the pictures below. They are not held-out scores.

| ![circles](docs/dataset-circles.png) | ![moons](docs/dataset-moons.png) | ![checker](docs/dataset-checker.png) |
|---|---|---|
| circles | moons | checker |

## Write pictures instead of watching

```bash
python3 -m littlebrain --dataset spiral --png frames --every 100
ffmpeg -framerate 10 -i frames/frame-%04d.png -vf 'scale=400:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse' littlebrain.gif
```

One 512 px PNG per frame, named in order. That second line is exactly how the GIF at the top was made, from frames the tool wrote.

Install it as a command if you prefer:

```bash
pip install -e .
littlebrain --dataset moons
```

## Flags

| flag | default | what it does |
|---|---|---|
| `--dataset` | `spiral` | which problem: `xor`, `circles`, `moons`, `spiral`, `rings`, `checker` |
| `--points` | `240` | how many training points to generate |
| `--hidden` | `16,16` | hidden layer sizes, comma separated |
| `--epochs` | `2000` | training epochs |
| `--lr` | `0.08` | learning rate |
| `--batch` | `32` | minibatch size |
| `--noise` | `0.05` | how smeared the generated points are |
| `--seed` | `1` | same seed, same run |
| `--every` | `100` | draw a frame every N epochs |
| `--cols`, `--rows` | `52`, `24` | terminal frame size in characters |
| `--png DIR` | off | write a PNG per frame into DIR |
| `--size` | `512` | PNG edge in pixels |
| `--res` | `96` | grid the network is sampled on |
| `--no-animate` | off | print only the final frame |
| `--ascii` | off | characters instead of colour |
| `--json` | off | machine-readable summary on stdout |

## How it works

**The network** (`littlebrain/net.py`, 160 lines). Two inputs, tanh hidden layers, a sigmoid output, binary cross-entropy loss. With sigmoid and cross-entropy the output error is just `p - y`, which is what makes the backward pass short: walk the layers in reverse, multiply by the incoming deltas, and scale by `1 - tanh²` on the way through each hidden layer. Weights start He-scaled, minibatches are drawn without replacement, and updates carry 0.9 momentum.

**The pictures** (`littlebrain/render.py`, 219 lines). The network is evaluated on a square grid over the input plane, and each probability is mapped through a colour ramp that runs from "says 0" to "says 1". The grid is interpolated up to the output size, then the training points are drawn on top: white discs with a dark ring for one class, near-black with a light ring for the other. The terminal version paints two samples per character cell with the upper half block, so a 52x24 character frame is really a 52x48 grid and the square field stays square. The PNG writer is about 20 lines of `struct` and `zlib`, no PIL.

**Files**

```text
littlebrain/net.py      the network: forward, gradients, minibatch SGD
littlebrain/data.py     the six generated problems and the colour ramps
littlebrain/render.py   colour fields, terminal frames, PNG writing
littlebrain/cli.py      argument parsing, training loop, the animation
tests/                  21 tests
examples/               a real JSON run and a real ASCII run
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

21 tests, about 2 seconds. They check:

- the analytic gradients against central finite differences on every weight and bias (worst error under 1e-6)
- that XOR is learned to 100%, that training lowers the loss, and that the history is well formed
- that each PNG is a real PNG: signature, IHDR, a CRC on every chunk, and a decompressed image of exactly `height * (1 + 3 * width)` bytes
- the CLI end to end: the JSON summary, the frame files, the ASCII fallback, and that piped output carries no escape codes
- ramp sampling, upscaling, and terminal frame geometry

## Honest limits

- Pure Python floats on one core. 2,000 epochs on 240 points takes about 4.4 seconds here, and each 512 px frame adds roughly half a second. Bigger networks get slow quickly.
- `checker` stops around 92% with 16x16 tanh units. Sharp corners want more capacity or a lot more epochs.
- The field is sampled on a grid (`--res`) and interpolated up, so it is smooth rather than exact at every pixel.
- Colour needs a 256-colour terminal and a font with the upper half block (most monospace fonts have it). Anything else falls back to characters.
- The PNG writer produces 8-bit RGB and no text. Titles and numbers are your terminal's job.
- The six datasets are generated from a seed, so there are no data files to download and no licence questions.

## Licence

MIT. See `LICENSE`.
