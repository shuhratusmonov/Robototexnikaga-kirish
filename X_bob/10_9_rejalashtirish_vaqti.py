"""10.9-paragraf. Onlayn rejalashtirish vaqti, yo'l sifati va sikl vaqti (10.27)-(10.29).
Rejalashtirish vaqti tugunlar soni bo'yicha baholanadi: bir tugun (to'qnashuv tekshiruvlari bilan) 0,5 ms."""
import numpy as np
from plan import OBS, Q0, Q1, rrt, rrt_connect, shortcut, path_length

C_NODE, W_EFF, T_OTHER, BUDGET = 0.5e-3, 1.5, 2.0, 0.30   # s/tugun, rad/s, s, s

def runs(n=30):
    R = {}
    for name in ('RRT', 'RRT-Connect'):
        rows = []
        for seed in range(n):
            rng = np.random.default_rng(seed)
            if name == 'RRT': p, V, P, k = rrt(Q0, Q1, OBS, rng); nv = len(V)
            else: p, nv, k = rrt_connect(Q0, Q1, OBS, rng)
            s = shortcut(p, OBS, np.random.default_rng(100 + seed), 200)
            rows.append((nv * C_NODE, path_length(p), path_length(s)))
        R[name] = np.array(rows)
    return R

def cycle(tp, L, pipeline):
    """(10.28)-(10.29): ketma-ket yoki parallel (harakat davomida keyingi yo'lni rejalashtirish)."""
    tm = L / W_EFF
    return (np.maximum(tp, tm) if pipeline else tp + tm) + T_OTHER

if __name__ == '__main__':
    R = runs(); out = {}
    for name, a in R.items():
        tp, L, Ls = a.T
        print(f"{name}: t_p mediana {np.median(tp):.3f} s, 95-persentil {np.percentile(tp, 95):.3f} s, "
              f"byudjetdan oshish {np.mean(tp > BUDGET):.0%}; uzunlik {L.mean():.2f} -> {Ls.mean():.2f} rad")
        for smooth in (False, True):
            for pipe in (False, True):
                Tc = cycle(tp, Ls if smooth else L, pipe).mean(); out[(name, smooth, pipe)] = Tc
                print(f"   qisqartirish={smooth!s:5s} parallel={pipe!s:5s}: sikl {Tc:.2f} s, {3600/Tc:.0f} dona/soat")
    a, b = out[('RRT', False, False)], out[('RRT-Connect', True, True)]
    print(f'eng yomon -> eng yaxshi: {a:.2f} -> {b:.2f} s ({(a-b)/a:.0%})')
    assert out[('RRT', True, False)] < out[('RRT-Connect', False, False)]   # silliqlash > algoritm tanlash
    assert abs(a - 7.36) < 0.01 and abs(b - 6.09) < 0.01
    print("barcha sinovlar o'tdi")

def chizma():
    """Rejalashtirish usuli, qisqartirish va parallel ishlashning siklga ta'siri."""
    import matplotlib.pyplot as plt
    nom = [f"{a}\n{'qisqartirilgan' if s else 'xom yo‘l'}, {'parallel' if p else 'ketma-ket'}" for a, s, p in out]; q = list(out.values())
    fig, ax = plt.subplots(figsize=(8.5, 5)); ax.bar_label(ax.barh(nom, q, color=["tab:green" if i == min(q) else "tab:blue" for i in q]), fmt="%.2f", padding=3)
    ax.invert_yaxis(); ax.set_xlim(5, 7.7); ax.set_xlabel("sikl vaqti, s (o'q 5 s dan boshlanadi)"); ax.tick_params(axis="y", labelsize=8); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
