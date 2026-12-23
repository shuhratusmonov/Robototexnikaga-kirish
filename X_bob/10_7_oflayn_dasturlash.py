"""10.7-paragraf. Oflayn dasturlash va avtomatik rejalashtirishning iqtisodiy samarasi (10.21)-(10.23)."""
N, T_TEACH, T_TOUCH, CP = 12, 40.0, 6.0, 300.0     # yangi mahsulot/yil, soat, soat, $/soat to'xtash
INV = 2 * 12500 + 6000 + 4 * 2500                   # litsenziya, o'qitish, 4 robot kalibrlash, $
MAINT = 0.2 * 2 * 12500                             # yillik litsenziya xizmati, $
AMORT = 3                                           # investitsiyani taqsimlash muddati, yil

def downtime_cost(t, n=N):                          # (10.21)
    return n * t * CP

if __name__ == '__main__':
    teach, olp = downtime_cost(T_TEACH), downtime_cost(T_TOUCH)
    saving = teach - olp - MAINT                     # (10.22)
    payback = INV / saving * 12                      # (10.22), oy
    n_be = (MAINT + INV / AMORT) / ((T_TEACH - T_TOUCH) * CP)   # (10.23)
    print(f'investitsiya {INV} $, o\'rgatish usulida to\'xtash {teach:.0f} $/yil, OLP bilan {olp:.0f} $/yil')
    print(f'sof tejam {saving:.0f} $/yil, qoplanish {payback:.1f} oy, zararsizlik nuqtasi {n_be:.2f} yangi mahsulot/yil')
    auto = 12 * (120 * 4 / 60 - 1.0) * 35            # oraliq nuqtalarni avtomatik rejalashtirish, $/yil
    print(f"to'qnashuvsiz oraliq nuqtalarni avtomatik qo'yish: muhandis vaqti tejami {auto:.0f} $/yil")
    assert INV == 41000 and saving == 117400 and abs(payback - 4.19) < 0.01 and abs(n_be - 1.83) < 0.01
    assert auto == 2940
    print("barcha sinovlar o'tdi")

def chizma():
    """Yillik xarajatning yangi mahsulotlar soniga bog'liqligi."""
    import matplotlib.pyplot as plt
    n = list(range(0, 16)); fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(n, [downtime_cost(T_TEACH, i) / 1000 for i in n], label="o'rgatish usuli"); ax.plot(n, [(downtime_cost(T_TOUCH, i) + MAINT + INV / AMORT) / 1000 for i in n], label="oflayn dasturlash (investitsiya bilan)")
    ax.axvline(n_be, color="gray", ls="--"); ax.annotate(f"zararsizlik nuqtasi {n_be:.2f}", (n_be, 100), (6, 0), textcoords="offset points")
    ax.set_xlabel("yangi mahsulotlar soni, ta/yil"); ax.set_ylabel("xarajat, ming $/yil"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
