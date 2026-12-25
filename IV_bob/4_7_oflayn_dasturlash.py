"""4.7-paragraf. Harakat vaqti (4.23), sikl vaqti (4.24), oflayn dasturlash iqtisodi (4.25)-(4.26)."""
import numpy as np
def t_move(d, v, a):                                            # (4.23) trapetsiya profili
    return d / v + v / a if d >= v * v / a else 2 * np.sqrt(d / a)
HARAKAT = [  # nom, masofa m, v m/s, a m/s^2, qo'shimcha vaqt s (ushlash, kutish)
    ('yaqinlashish', 0.80, 1.5, 6.0, 0.0), ('aniq tushish', 0.10, 0.25, 2.0, 0.0),
    ('ushlash', 0.0, 1, 1, 0.40), ('ko\'tarilish', 0.10, 0.25, 2.0, 0.0),
    ('o\'tish', 1.20, 1.5, 6.0, 0.0), ('aniq tushish', 0.08, 0.25, 2.0, 0.0),
    ('qo\'yish', 0.0, 1, 1, 0.30), ('qaytish', 1.10, 1.5, 6.0, 0.0)]
def sikl(h):                                                    # (4.24)
    return sum((t_move(d, v, a) if d > 0 else 0) + w for _, d, v, a, w in h)
if __name__ == '__main__':
    for nom, d, v, a, w in HARAKAT:
        print(f'{nom:14s} {((t_move(d, v, a) if d > 0 else 0) + w):.3f} s')
    T = sikl(HARAKAT); print('sikl vaqti', round(T, 2), 's')
    assert abs(t_move(0.8, 1.5, 6.0) - (0.8/1.5 + 0.25)) < 1e-12 and abs(t_move(0.1, 2, 2) - 2*np.sqrt(0.05)) < 1e-12
    # iqtisod: o'rgatish (teach) va oflayn dasturlash
    n, t_teach, t_olp, c_h = 12, 16.0, 2.0, 450.0               # (4.25)
    tejam = n * (t_teach - t_olp) * c_h; I, C = 28000, 4000
    print('yillik tejam', tejam, ' qoplanish', round(I / (tejam - C), 2), 'yil')
    print('zararsizlik nuqtasi n* =', round((I / 3 + C) / ((t_teach - t_olp) * c_h), 2), 'yangi dastur/yil (3 yilda qoplash)')  # (4.26)
    # sezgirlik: oflayn dasturni ko'chirish 2 soatdan uzoqroq cho'zilsa-chi?
    for t in (0.0, 2.0, 4.0, 6.0):
        E = n * (t_teach - t) * c_h
        print(f't_olp = {t:.0f} soat: tejam {E:.0f}, qoplanish {I / (E - C):.2f} yil, n* = {(I / 3 + C) / ((t_teach - t) * c_h):.2f}')
    print('barcha sinovlar o\'tdi')

def chizma():
    """Siklning vaqt diagrammasi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4)); t = 0
    for i, (nom, d, v, a, w) in enumerate(HARAKAT):
        q = (t_move(d, v, a) if d > 0 else 0) + w
        ax.barh(i, q, left=t, color="tab:blue" if d > 0 else "tab:orange"); ax.text(t + q + 0.05, i, f"{q:.2f} s", va="center", fontsize=8); t += q
    ax.set_yticks(range(len(HARAKAT))); ax.set_yticklabels([h[0] for h in HARAKAT]); ax.invert_yaxis(); ax.set_xlim(0, t + 0.6)
    ax.set_title(f"sikl vaqti {t:.2f} s (ko'k - harakat, sariq - ushlash va qo'yish)"); ax.set_xlabel("vaqt, s"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
