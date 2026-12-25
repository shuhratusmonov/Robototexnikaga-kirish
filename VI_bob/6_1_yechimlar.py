"""6.1-paragraf. Yechimlarning mavjudligi va ko'pligi: (6.2), 6.1-rasm."""
import numpy as np
from ik_planar import ik_2R, fk_2R, n_solutions, wrap, L1, L2

LIM = np.radians([[-10, 170], [-150, 150]])

def choose(sols, current):
    """Chegaradagi yechimlardan eng yaqini. Farq wrap qilinmaydi: bo'g'im tayanchdan aylanib o'tolmaydi."""
    ok = [s for s in sols if all(LIM[i, 0] <= s[i] <= LIM[i, 1] for i in range(2))]
    return min(ok, key=lambda s: np.abs(np.array(s) - current).sum()) if ok else None

if __name__ == '__main__':
    sols = [np.array(ik_2R(0.5, 0.3, e)) for e in (1, -1)]
    for s in sols:
        print(np.degrees(s).round(2)); assert np.allclose(fk_2R(*s), [0.5, 0.3])
    best = choose(sols, np.radians([50, -60]))
    print('tanlandi:', np.degrees(best).round(2))
    assert np.allclose(np.degrees(best), [59.45, -67.98], atol=0.01)
    # tayanch: theta2 = 150 dan -150 gacha yo'l 60 emas, 300 grad, shuning uchun ikkinchisi yaqinroq
    assert np.allclose(choose(np.radians([[0, -150], [80, 60]]), np.radians([0, 150])), np.radians([80, 60]))
    assert n_solutions(0.5, 0.3) == 2 and n_solutions(0.7, 0) == 1 and n_solutions(0.05, 0) == 0
    rng = np.random.default_rng(0)
    for _ in range(1000):
        t = rng.uniform(-np.pi, np.pi, 2); x, y = fk_2R(*t)
        cand = [ik_2R(x, y, e) for e in (1, -1)]
        assert any(np.allclose(wrap(np.array(c) - t), 0, atol=1e-7) for c in cand)
    print("barcha sinovlar o'tdi")

def chizma():
    """Yetish sohasi, bitta nuqtaga ikki yechim va bo'g'im burchaklari."""
    import matplotlib.pyplot as plt
    a = np.linspace(0, 2*np.pi, 300); fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    ax.fill((L1 + L2)*np.cos(a), (L1 + L2)*np.sin(a), color="tab:blue", alpha=0.15, label="yetish sohasi"); ax.fill(abs(L1 - L2)*np.cos(a), abs(L1 - L2)*np.sin(a), color="white")
    for r in (abs(L1 - L2), L1 + L2): ax.plot(r*np.cos(a), r*np.sin(a), "--", color="gray", lw=1)
    for i, (s, c) in enumerate(zip(sols, ("tab:blue", "tab:orange"))):
        p1 = L1*np.array([np.cos(s[0]), np.sin(s[0])]); g = np.degrees(s); nom = f"{i+1}-yechim ({g[0]:.1f}; {g[1]:.1f}) grad"
        ax.plot([0, p1[0], 0.5], [0, p1[1], 0.3], "o-", color=c, lw=4, label=nom); ax2.plot(*g, "o", color=c, ms=11, label=nom)
    ax.plot(0.5, 0.3, "x", color="tab:red", ms=13, mew=3, label="nishon"); ax.set_ylim(-0.95, 0.75); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_title("bitta nuqta, ikki qo'l holati"); ax.legend(fontsize=8, loc="lower center", ncol=2)
    ax2.axhline(0, color="gray", ls="--", lw=1); ax2.text(-170, 4, "theta2 = 0: qo'l to'liq cho'zilgan", color="gray"); ax2.set_xlim(-180, 180); ax2.set_ylim(-180, 180); ax2.set_aspect("equal")
    ax2.set_xlabel("theta1, grad"); ax2.set_ylabel("theta2, grad"); ax2.set_title("konfiguratsiyalar fazosida bu ikki alohida nuqta"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
