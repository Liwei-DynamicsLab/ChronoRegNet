"""Smoke checks against the built Conda package."""

import numpy as np

from chronoregnet.circagrn.sde_model import deterministic_top_fraction

keep = deterministic_top_fraction(np.array([3.0, 1.0, 2.0]), 1 / 3)
assert np.asarray(keep).shape == (3,)
assert np.asarray(keep).sum() == 1
