"""13.1-paragraf. Omni va mekanum g'ildirakli robotlar: asos tezlik vinti V_b dan g'ildirak tezliklari
(13.1)-(13.2) va asos koordinatalaridan fazoviy koordinatalarga o'tish (13.3)."""
import numpy as np
from mobile import H_mecanum, H_omni3, body_to_space

H = H_mecanum(r=0.05, l=0.20, w=0.15)
res = {}
for name, Vb in (("oldinga", [0, 0.5, 0]), ("yon tomonga", [0, 0, 0.5]),
                 ("joyida burilish", [0.5, 0, 0]), ("aralash", [0.2, 0.3, 0.3])):
    res[name] = H @ Vb                                    # (13.2)
    print(f"{name:16s} V_b = {Vb}: u = {np.round(res[name], 2)} rad/s")
V = np.linalg.pinv(H) @ res["aralash"]                    # teskari masala
print("tiklangan V_b:", np.round(V, 3))
H3 = H_omni3(r=0.04, d=0.15)
print("3 omni, v_x = 0,3 m/s:", np.round(H3 @ [0, 0.3, 0], 2))   # (13.1)
qd = body_to_space(np.pi / 2, [0.0, 0.5, 0.0])            # (13.3): phi = 90 gr
print("phi = 90 gr da oldinga harakat fazoda:", np.round(qd, 3))
assert np.allclose(res["aralash"], [-1.4, 13.4, 1.4, 10.6]) and np.allclose(V, [0.2, 0.3, 0.3])
assert np.allclose(H3 @ [0, 0.3, 0], [-7.5, 3.75, 3.75]) and np.allclose(qd, [0, 0, 0.5])
print("barcha sinovlar o'tdi")
