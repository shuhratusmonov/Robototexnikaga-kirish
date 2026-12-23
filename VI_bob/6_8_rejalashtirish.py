"""6.8-paragraf. Jonson qoidasi, umumiy davomiylik (6.32), ikki bosqichli robot kataklari."""
import itertools
ISH = {'A': (14, 9), 'B': (6, 12), 'C': (11, 15), 'D': (8, 5), 'E': (13, 7), 'F': (5, 10)}   # min: payvandlash, nazorat
def makespan(seq, d=ISH):                                        # (6.32)
    t1 = t2 = 0
    for j in seq: a, b = d[j]; t1 += a; t2 = max(t2, t1) + b
    return t2
def johnson(d=ISH):                                              # Jonson qoidasi
    I = sorted([j for j in d if d[j][0] < d[j][1]], key=lambda j: d[j][0])
    II = sorted([j for j in d if d[j][0] >= d[j][1]], key=lambda j: -d[j][1])
    return I + II
if __name__ == '__main__':
    s = johnson(); print('Jonson ketma-ketligi', ''.join(s), 'Cmax', makespan(s))
    print('alifbo tartibi Cmax', makespan('ABCDEF'))
    best = min(makespan(p) for p in itertools.permutations(ISH)); print('to\'liq saralash Cmax', best)
    assert makespan(s) == best
    print('barcha sinovlar o\'tdi')

def chizma():
    """Ikki tartib uchun Gant diagrammalari."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax_i, tartib, nom in ((ax[0], "ABCDEF", "alifbo tartibi"), (ax[1], s, "Jonson qoidasi")):
        t1 = t2 = 0
        for k, j in enumerate(tartib):
            x, y = ISH[j]; b2 = max(t2, t1 + x)
            for sat, bosh, q in ((1, t1, x), (0, b2, y)):
                ax_i.barh(sat, q, left=bosh, color=f"C{ord(j) - 65}", edgecolor="white"); ax_i.text(bosh + q / 2, sat, j, ha="center", va="center", color="white")
            t1 += x; t2 = b2 + y
        ax_i.set_yticks([0, 1]); ax_i.set_yticklabels(["nazorat", "payvandlash"]); ax_i.set_title(f"{nom}: Cmax = {t2} min")
    ax[1].set_xlabel("vaqt, min"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
