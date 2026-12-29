"""A simulated event camera, for digits that were drawn rather than recorded.

N-MNIST was recorded by moving a real event camera in three quick movements in
front of each MNIST digit. This does the same with a picture: it slides the
picture along the same three-sided path and lets each pixel report every time
its brightness has changed enough. The path, its timing and the polarity were
matched to the real recordings. docs/js/camera.js is the same code for the
browser.
"""

import math

import numpy as np

from .data import SIZE

SUBSTEPS = 100            # of 3 ms each
STEP = 3000
# Corners of the path in pixels, as an offset of the picture (x, y).
PATH = [(-3.2, -2.75), (-1.4, 3.45), (2.7, -2.5), (-3.2, -2.75)]
CORNERS = [0.0, 0.31, 0.68, 1.06]  # when each corner is reached, as a share of 300 ms
THRESHOLD = 0.37          # change in log brightness that makes a pixel fire
FLOOR = 0.12              # keeps log() finite where there is no ink


def offset(progress):
    """Where the picture is after a share `progress` (0 to 1) of the recording."""
    side = 0 if progress < CORNERS[1] else 1 if progress < CORNERS[2] else 2
    f = (progress - CORNERS[side]) / (CORNERS[side + 1] - CORNERS[side])
    f = (1 - math.cos(math.pi * f)) / 2  # each movement speeds up, then slows down
    (x0, y0), (x1, y1) = PATH[side], PATH[side + 1]
    return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f


def shifted(images, dx, dy):
    """The 28 x 28 pictures on the 34 x 34 sensor, moved by a fraction of a pixel."""
    edge = 4  # spare room, so a picture may slide past the sensor's edge
    x, y = 3 + dx + edge, 3 + dy + edge
    ix, iy = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - ix, y - iy
    out = np.zeros((len(images), SIZE + 2 * edge, SIZE + 2 * edge), dtype=np.float32)
    for oy, wy in ((0, 1 - fy), (1, fy)):
        for ox, wx in ((0, 1 - fx), (1, fx)):
            out[:, iy + oy : iy + oy + 28, ix + ox : ix + ox + 28] += wy * wx * images
    return out[:, edge:-edge, edge:-edge]


def record(images):
    """images: (n, 28, 28), 0 to 1. Returns events (image, x, y, polarity, time)."""
    images = np.asarray(images, dtype=np.float32)
    ref = np.log(FLOOR + shifted(images, *offset(0)))
    found = []
    for k in range(1, SUBSTEPS + 1):
        level = np.log(FLOOR + shifted(images, *offset(k / SUBSTEPS)))
        # The 1.001 settles changes that land right on the threshold the same
        # way in Python and in the browser.
        jumps = np.trunc((level - ref) / THRESHOLD * 1.001)
        for polarity, hit in ((0, jumps > 0), (1, jumps < 0)):  # as in N-MNIST
            n, y, x = np.nonzero(hit)
            found.append(np.stack([n, x, y, np.full(len(n), polarity), np.full(len(n), (k - 1) * STEP)], 1))
        ref += jumps * THRESHOLD
    return np.concatenate(found)
