"""7.9-paragraf. Quvvatni rejalashtirish: kataklar soni (7.35) va bosqichli investitsiya NPV si."""
import math
def kataklar(D, C, u=0.85): return math.ceil(D / (C * u))               # (7.35)
if __name__ == '__main__':
    D0, g, C, I, r = 9.0, 0.15, 4.2, 260.0, 0.14       # mln dona/yil, o'sish, katak quvvati, ming $, stavka
    n = [kataklar(D0 * (1 + g) ** t, C) for t in range(6)]; print('yillar bo\'yicha kataklar:', n)
    bosq = sum(I * (n[t] - (n[t - 1] if t else 0)) / (1 + r) ** t for t in range(6))
    birda = I * n[-1]; print('bosqichli: %.0f ming $ (joriy qiymat); birdaniga: %.0f ming $' % (bosq, birda))
    assert n == [3, 3, 4, 4, 5, 6] and bosq < birda
    print("barcha sinovlar o'tdi")

def chizma():
    """Talab va o'rnatilgan quvvat."""
    import matplotlib.pyplot as plt
    yil = list(range(6))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(yil, [k * C * 0.85 for k in n], color="tab:blue", alpha=0.5, label="bosqichli quvvat (85 % yuklanish)")
    for t in yil: ax.text(t, n[t] * C * 0.85 + 0.2, f"{n[t]} katak", ha="center")
    ax.plot(yil, [D0 * (1 + g) ** t for t in yil], "o-", color="tab:red", label="talab")
    ax.set_xlabel("yil"); ax.set_ylabel("mln dona/yil"); ax.legend(loc="lower right")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
