"""5.9-paragraf. Hayotiy sikl xarajati (5.37) va ekvivalent yillik xarajat (5.38): modernizatsiya yoki almashtirish."""
def lcc(I, C, r, N, S=0.0):                                       # (5.37)
    return I + sum(C[t - 1] / (1 + r) ** t for t in range(1, N + 1)) - S / (1 + r) ** N
def eac(L, r, N):                                                 # (5.38)
    return L * r / (1 - (1 + r) ** -N)
if __name__ == '__main__':
    r = 0.14
    mod = lcc(42000, [9800 + 600 * t for t in range(1, 6)], r, 5, 4000)     # eski robotni modernizatsiya, 5 yil
    yan = lcc(118000, [5200] * 10, r, 10, 15000)                            # yangi robot, 10 yil
    print('modernizatsiya: LCC %.0f $, EAC %.0f $/yil' % (mod, eac(mod, r, 5)))
    print('yangi robot:    LCC %.0f $, EAC %.0f $/yil' % (yan, eac(yan, r, 10)))
    print('yangi robot, unumdorlik samarasi 6000 $/yil bilan: %.0f $/yil' % (eac(yan, r, 10) - 6000))
    assert eac(mod, r, 5) < eac(yan, r, 10) and eac(yan, r, 10) - 6000 < eac(mod, r, 5)
    print("barcha sinovlar o'tdi")

def chizma():
    """Ekvivalent yillik xarajatlarni taqqoslash."""
    import matplotlib.pyplot as plt
    q = [eac(mod, r, 5), eac(yan, r, 10), eac(yan, r, 10) - 6000]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar_label(ax.bar(["modernizatsiya", "yangi robot", "yangi robot,\nunumdorlik samarasi bilan"], q, color=["tab:orange", "tab:blue", "tab:green"]), fmt="%.0f")
    ax.set_ylabel("EAC, $/yil")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
