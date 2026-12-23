"""1.8-paragraf. Tarmoq grafigi: erta/kech muddatlar (1.24)-(1.25), xavf qiymati (1.26)."""
ISH = {'A': (3, []), 'B': (6, ['A']), 'C': (10, ['B']), 'D': (4, ['B']), 'E': (5, ['D']),
       'F': (3, ['C', 'E']), 'G': (2, ['F']), 'H': (4, ['G'])}           # hafta
def cpm(ish=ISH):
    ES, EF = {}, {}
    for j in ish:                                                        # (1.24)
        ES[j] = max([EF[i] for i in ish[j][1]], default=0); EF[j] = ES[j] + ish[j][0]
    T = max(EF.values()); LF, LS = {}, {}
    for j in reversed(list(ish)):
        LF[j] = min([LS[k] for k in ish if j in ish[k][1]], default=T); LS[j] = LF[j] - ish[j][0]
    return T, {j: LS[j] - ES[j] for j in ish}                            # (1.25)
XAVF = [('robot yetkazib berish kechikishi', 0.30, 4, 9500), ('ushlagich qayta loyihalash', 0.20, 3, 12000),
        ('xodimlar qarshiligi', 0.25, 2, 6000), ('MES integratsiya muammosi', 0.15, 3, 15000)]
if __name__ == '__main__':
    T, zax = cpm(); kr = [j for j in ISH if zax[j] == 0]
    print('loyiha davomiyligi', T, 'hafta; kritik yo\'l', '-'.join(kr), '; zaxiralar', zax)
    emv = [(n, p * (w * 4000 + c)) for n, p, w, c in XAVF]               # (1.26): 1 hafta kechikish = 4000 $
    for n, e in sorted(emv, key=lambda x: -x[1]): print(f'  {n:34s} EMV = {e:7.0f} $')
    print("jami EMV", round(sum(e for _, e in emv))); assert round(sum(e for _, e in emv)) == 20000
    assert T == 28 and kr == ['A', 'B', 'C', 'F', 'G', 'H'] and zax['D'] == 1 and zax['E'] == 1
    print("barcha sinovlar o'tdi")

def chizma():
    """Loyiha ishlarining Gant diagrammasi."""
    import matplotlib.pyplot as plt
    bosh = {}
    for j, (t, oldin) in ISH.items(): bosh[j] = max([bosh[i] + ISH[i][0] for i in oldin], default=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (j, (t, _)) in enumerate(ISH.items()):
        ax.barh(i, t, left=bosh[j], color="tab:red" if zax[j] == 0 else "tab:blue")
        if zax[j]: ax.barh(i, zax[j], left=bosh[j] + t, color="none", edgecolor="gray", hatch="///")
        ax.text(bosh[j] + t / 2, i, f"{t}", color="white", ha="center", va="center")
    ax.set_yticks(range(len(ISH))); ax.set_yticklabels(list(ISH)); ax.invert_yaxis()
    ax.set_title("qizil - kritik yo'l, ko'k - zaxirali ishlar, shtrix - zaxira"); ax.set_xlabel("hafta"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
