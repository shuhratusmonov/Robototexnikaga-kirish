"""4.3-paragrafdagi olti bo'g'imli kollaborativ robot modeli (fazoviy shakl)."""
import numpy as np
from kin import screw_rev
W1, W2, L1, L2, H1, H2 = 0.109, 0.082, 0.425, 0.392, 0.089, 0.095
M = np.array([[-1, 0, 0, L1 + L2], [0, 0, 1, W1 + W2], [0, 1, 0, H1 - H2], [0, 0, 0, 1.]])  # (4.11)
_w = [[0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, -1], [0, 1, 0]]
_q = [[0, 0, 0], [0, 0, H1], [L1, 0, H1], [L1 + L2, 0, H1], [L1 + L2, W1, 0], [L1 + L2, 0, H1 - H2]]
S = [screw_rev(w, q) for w, q in zip(_w, _q)]
