"""10.6-paragraf. Sun'iy potensial maydon (10.15)-(10.17), yo'lni qisqartirish (10.20)
va optimallashtirish (10.18)-(10.19)."""
import numpy as np
from plan import (OBS, Q0, Q1, potential_path, rrt, shortcut, optimize_path, resample,
                  path_length, clearance, edge_free)

def smooth_metric(Q, ds=0.05):
    return float(np.sum(np.diff(Q, 2, axis=0)**2) / ds**2)

if __name__ == '__main__':
    g = np.array([1.0, 0.0])
    for name, C, y0 in (('bitta doira, y0 = 0', [(0.5, 0, 0.15)], 0.0), ('bitta doira, y0 = 0,05', [(0.5, 0, 0.15)], 0.05),
                        ('U-simon to\'siq, y0 = 0,3', [(0.55, 0.15, 0.1), (0.55, -0.15, 0.1), (0.7, 0, 0.08)], 0.3)):
        X = potential_path([0, y0], g, C); print(f'{name:24s}: to\'xtadi {X[-1].round(3)}, maqsadgacha {np.linalg.norm(X[-1]-g):.3f} m')
    assert np.linalg.norm(potential_path([0, 0.05], g, [(0.5, 0, 0.15)])[-1] - g) < 0.02
    assert np.linalg.norm(potential_path([0, 0.3], g, [(0.55, 0.15, 0.1), (0.55, -0.15, 0.1), (0.7, 0, 0.08)])[-1] - g) > 0.5
    p, *_ = rrt(Q0, Q1, OBS, np.random.default_rng(0))
    s = shortcut(p, OBS, np.random.default_rng(1), 200); S = resample(s)
    o = optimize_path(s, OBS, w=0.5, d0=0.05, iters=500)
    for name, P, Q in (('RRT', p, resample(p)), ('qisqartirilgan', s, S), ('optimallashtirilgan', o, o)):
        inner = clearance(Q[5:-5], OBS).min()
        print(f'{name:20s}: uzunlik {path_length(P):.3f} rad, silliqlik {smooth_metric(Q):6.2f}, ichki eng kichik masofa {inner*1e3:.0f} mm')
    assert round(path_length(p), 3) == 6.943 and round(path_length(s), 3) == 5.586
    assert all(edge_free(a, b, OBS, 0.005) for a, b in zip(o[:-1], o[1:]))
    assert smooth_metric(o) < smooth_metric(S) / 2 and clearance(o[5:-5], OBS).min() > clearance(S[5:-5], OBS).min()
    print("barcha sinovlar o'tdi")
