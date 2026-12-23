"""1.7-paragraf. Raqamli yetuklik indeksi (1.22) va mehnat unumdorligi (1.23)."""
import numpy as np
YON = ['strategiya va boshqaruv', 'jarayonlar va standartlar', 'texnologiya va uskuna', "ma'lumotlar va IT/OT", 'xodimlar va kompetensiya', 'xavfsizlik va sifat']
W = np.array([0.20, 0.20, 0.15, 0.15, 0.20, 0.10])
HOZIR = np.array([2, 2, 3, 1, 2, 3]); MAQSAD = np.array([4, 3, 4, 3, 4, 4])
def indeks(s, w=W): return float(w @ s / 5)                    # (1.22)
if __name__ == '__main__':
    print('hozirgi indeks %.2f, maqsad %.2f' % (indeks(HOZIR), indeks(MAQSAD)))
    g = W * (MAQSAD - HOZIR); o = np.argsort(-g)
    for i in o: print(f'  {YON[i]:28s} farq {MAQSAD[i]-HOZIR[i]}  vaznli {g[i]:.2f}')
    Q0, L0, Q1, L1 = 120000, 40, 150000, 34                     # (1.23)
    p0, p1 = Q0 / L0, Q1 / L1; print('unumdorlik', p0, round(p1), 'o\'sish %', round(100 * (p1 / p0 - 1), 1))
    assert abs(indeks(HOZIR) - 0.42) < 1e-9
    print('barcha sinovlar o\'tdi')

def chizma():
    """Hozirgi va maqsadli yetuklik darajalari."""
    import matplotlib.pyplot as plt
    b = np.r_[np.linspace(0, 2 * np.pi, len(YON), endpoint=False), 0]
    fig, ax = plt.subplots(figsize=(7.5, 6), subplot_kw=dict(polar=True))
    for s, c, nom in ((HOZIR, "tab:blue", "hozir"), (MAQSAD, "tab:orange", "maqsad")):
        q = np.r_[s, s[0]]; ax.plot(b, q, "o-", color=c, label=f"{nom}: M = {indeks(s):.2f}"); ax.fill(b, q, color=c, alpha=0.15)
    ax.set_xticks(b[:-1]); ax.set_xticklabels([y.replace(" va ", "\nva ") for y in YON], fontsize=8)
    ax.set_ylim(0, 5); ax.set_yticks(range(1, 6)); ax.legend(loc="lower right", bbox_to_anchor=(1.2, -0.12))
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
