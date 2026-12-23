"""4.9-paragraf. Hodisalar jurnali bo'yicha to'xtashlar Pareto tahlili (4.31) va MTBF/MTTR."""
JURNAL = [('ushlagich datchigi', 14, 6.5), ('detal kelmadi (konveyer)', 22, 3.0), ('payvand simi tugadi', 9, 4.0),
          ('to\'qnashuv / qayta ishga tushirish', 4, 25.0), ('xavfsizlik eshigi ochildi', 31, 1.5),
          ('dastur xatosi', 3, 18.0), ('gorelka tozalash (rejadan tashqari)', 11, 5.0)]   # (sabab, soni, o'rtacha min)
if __name__ == '__main__':
    J = sorted(((s, n, n * t) for s, n, t in JURNAL), key=lambda x: -x[2]); T = sum(x[2] for x in J); c = 0
    for s, n, d in J:
        c += d; print(f'{s:38s} {n:3d} marta {d:6.1f} min  jamlangan {100 * c / T:5.1f} %')   # (4.31)
    ish = 22 * 450 - T; n = sum(x[1] for x in J)
    NOS = ("to'qnashuv", 'ushlagich', 'dastur')                       # nosozliklar (katak aybi bilan)
    F = [x for x in J if x[0].startswith(NOS)]; nf = sum(x[1] for x in F); Tf = sum(x[2] for x in F)
    print('jami to\'xtash %.1f min; MTBS %.1f min; MTBF %.1f min; MTTR %.2f min' % (T, ish / n, ish / nf, Tf / nf))
    assert nf == 21 and abs(Tf - 245) < 1e-9 and round(ish / nf) == 450
    assert J[0][0].startswith("to'qnashuv") and abs(T - 448.5) < 1e-9
    print("barcha sinovlar o'tdi")

def chizma():
    """To'xtashlarning Pareto diagrammasi."""
    import matplotlib.pyplot as plt
    nom = [s for s, _, _ in J]; q = [d for _, _, d in J]; jam = [100 * sum(q[:i + 1]) / T for i in range(len(q))]
    fig, ax = plt.subplots(figsize=(9, 5)); ax.bar(range(len(q)), q, color="tab:blue"); ax.set_ylabel("to'xtash, min")
    ax.set_xticks(range(len(q))); ax.set_xticklabels(nom, rotation=30, ha="right", fontsize=8)
    ax2 = ax.twinx(); ax2.plot(range(len(q)), jam, "o-", color="tab:red"); ax2.axhline(80, color="gray", ls="--", lw=1)
    ax2.set_ylim(0, 105); ax2.set_ylabel("jamlangan ulush, %"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
