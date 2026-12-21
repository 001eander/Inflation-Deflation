"""Same unit-sphere sampler as direction/01-noise-direction/diagnostics/geometry.py.

Based on https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/datasets/sphere_simulator.py
"""

import numpy as np


def sample(rng, count):
    a, b, c = rng.multinomial(count, (1 / 3, 1 / 3, 1 / 3))
    pi = np.pi
    lon_a = rng.vonmises(0, 0, a) + pi
    colat_a = (rng.vonmises(0, 50, a) + pi) / 2
    colat_b = rng.vonmises(-pi, 6, b) / 2 + pi / 2
    lon_b = rng.vonmises(-pi / 2, 6, b) + pi
    colat_c = rng.vonmises(pi, 6, c) / 2 + pi / 2
    lon_c = rng.vonmises(pi / 2, 6, c) + pi
    theta = np.concatenate([colat_a, colat_b, colat_c])
    phi = np.concatenate([lon_a, lon_b, lon_c])
    return np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
