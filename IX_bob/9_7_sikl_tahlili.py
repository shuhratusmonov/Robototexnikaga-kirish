"""9.7-paragraf. Robot siklini tahlil qilish: aniq nuqtalar va silliq o'tish (zona) (9.33)-(9.35)."""
import numpy as np
from traj import trap_time

# (nomi, turi, masofa, v, a) -- LIN: m, m/s, m/s^2; PTP: rad, rad/s, rad/s^2; WAIT: s
SIKL = [('yaqinlashish', 'LIN', 0.10, 1.0, 5.0), ('ushlash', 'WAIT', 0.30), ('ko\'tarilish', 'LIN', 0.10, 1.0, 5.0),
        ('ko\'chirish', 'PTP', np.radians(120), 3.0, 10.0), ('tushish', 'LIN', 0.10, 1.0, 5.0), ('qo\'yish', 'WAIT', 0.20),
        ('ko\'tarilish', 'LIN', 0.10, 1.0, 5.0), ('qaytish', 'PTP', np.radians(120), 3.0, 10.0), ('signal kutish', 'WAIT', 0.20)]
ZONA = [(2, 3), (3, 4), (6, 7)]          # silliq o'tiladigan juft harakatlar (kutishdan oldin emas)

def seg_time(m):
    return m[2] if m[1] == 'WAIT' else trap_time(*m[2:])

def acc_time(m):
    """Tezlanish (sekinlashish) bosqichi davomiyligi."""
    d, v, a = m[2:]; v = min(v, np.sqrt(d * a)); return v / a

def cycle(zona=False):
    T = sum(seg_time(m) for m in SIKL)
    if zona: T -= sum((acc_time(SIKL[i]) + acc_time(SIKL[j])) / 2 for i, j in ZONA)     # (9.35)
    return T

def capacity(Tc, oee=0.80):
    return 3600 / Tc * oee                                                           # (9.34)

if __name__ == '__main__':
    for m in SIKL: print(f'{m[0]:14s} {m[1]:4s} {seg_time(m):.3f} s')
    T1, T2 = cycle(), cycle(True)
    print(f'aniq nuqtalar: {T1:.3f} s -> {capacity(T1):.0f} dona/soat;  zona bilan: {T2:.3f} s -> {capacity(T2):.0f} dona/soat ({100*(1-T2/T1):.0f} % tez)')
    assert np.isclose(T1, 3.828, atol=1e-3) and np.isclose(T2, 3.166, atol=1e-3)
    assert round(capacity(T1)) == 752 and round(capacity(T2)) == 910
    takt = 3600 / 900; print(f'talab 900 dona/soat: takt {takt:.2f} s, OEE hisobga olingan ruxsat {takt*0.8:.2f} s')
    assert T1 > takt * 0.8 > T2
    print("barcha sinovlar o'tdi")

def chizma():
    """Siklning vaqt diagrammasi va silliq o'tish samarasi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[2, 1])); t = 0
    for i, m in enumerate(SIKL):
        q = seg_time(m); ax1.barh(i, q, left=t, color={"LIN": "tab:blue", "PTP": "tab:green", "WAIT": "tab:orange"}[m[1]]); ax1.text(t + q + 0.04, i, f"{q:.2f}", va="center", fontsize=8); t += q
    ax1.set_yticks(range(len(SIKL))); ax1.set_yticklabels([m[0] for m in SIKL]); ax1.invert_yaxis(); ax1.set_xlim(0, t + 0.4); ax1.set_xlabel("vaqt, s")
    ax1.set_title("ko'k - to'g'ri chiziq, yashil - bo'g'im harakati, sariq - kutish", fontsize=9)
    ax2.bar_label(ax2.bar(["aniq\nnuqtalar", "silliq\no'tish"], [T1, T2], color=["gray", "tab:green"]), fmt="%.2f", label_type="center")
    ax2.axhline(takt * 0.8, color="tab:red", ls="--", label=f"ruxsat etilgan {takt * 0.8:.1f} s"); ax2.set_ylim(0, 4.6); ax2.set_ylabel("sikl vaqti, s"); ax2.legend(); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
