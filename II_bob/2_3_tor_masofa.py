"""Robototexnikaga kirish darsligi, 2.3-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def wrap(a):
    """Burchakni [-pi, pi) oralig'iga keltirish."""
    return (a + np.pi) % (2*np.pi) - np.pi

def shortest_delta(th_a, th_b):
    """Tor (T^n) bo'yicha eng qisqa farq (2.3)."""
    return wrap(np.asarray(th_b) - np.asarray(th_a))

a = np.radians([170, -170]); b = np.radians([-170, 170])
print("oddiy ayirma:", np.degrees(b - a))
print("eng qisqa:   ", np.degrees(shortest_delta(a, b)).round(6))

# Sinovlar: natija [-180, 180) oralig'ida va a + delta = b (2*pi aniqligida)
d = shortest_delta(a, b)
assert np.all(np.abs(d) <= np.pi)
assert np.allclose(wrap(a + d - b), 0)
print("barcha sinovlar o'tdi")
