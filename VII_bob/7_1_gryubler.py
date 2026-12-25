"""7.1-paragraf. Gryubler formulasi (7.1) va 7.1-jadval."""
def gruebler(m, N, J, f, idle=0):
    """Erkinlik darajasi; idle -- ichki harakatlar soni (ayiriladi)."""
    return m * (N - 1 - J) + sum(f) - idle

JADVAL = [  # nom, m, N, J, f ro'yxati, kutilgan dof
    ("To'rt zvenoli", 3, 4, 4, [1]*4, 1),
    ("Besh zvenoli", 3, 5, 5, [1]*5, 2),
    ("Krivoship-shatun", 3, 4, 4, [1]*4, 1),
    ("3xRPR", 3, 8, 9, [1]*9, 3),
    ("3xRRR", 3, 8, 9, [1]*9, 3),
    ("Styuart-Goff 6xUPS", 6, 14, 18, [2]*6 + [1]*6 + [3]*6, 6),
    ("Tripod 3xUPS + UP", 6, 9, 11, [2]*4 + [1]*4 + [3]*3, 3),
]
if __name__ == '__main__':
    for nom, m, N, J, f, kut in JADVAL:
        d = gruebler(m, N, J, f)
        print(f'{nom:22s} m={m} N={N:2d} J={J:2d} sum f={sum(f):2d} -> dof={d}')
        assert d == kut
    # 6xSPS: har bir tayanch o'z o'qi atrofida erkin aylanadi (6 ta ichki harakat)
    d_formal = gruebler(6, 14, 18, [3]*6 + [1]*6 + [3]*6)
    print('6xSPS formal:', d_formal, ' ichki harakatlarsiz:', gruebler(6, 14, 18, [3]*6 + [1]*6 + [3]*6, idle=6))
    assert d_formal == 12 and gruebler(6, 14, 18, [3]*6 + [1]*6 + [3]*6, idle=6) == 6
    print('barcha sinovlar o\'tdi')

def chizma():
    """Gryubler formulasining ikki hadi va natijasi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    qator = [(nom, sum(f), m*(N - 1 - J)) for nom, m, N, J, f, _ in JADVAL]
    for k, (nom, f, t) in enumerate(qator):
        ax.barh(k + 0.18, f, 0.34, color="tab:blue", label="bo'g'imlar erkinligi: sum f" if k == 0 else None)
        ax.barh(k - 0.18, t, 0.34, color="tab:red", label="m(N - 1 - J)" if k == 0 else None)
        ax.text(max(f, t, 0) + 0.6, k, f"dof = {f + t}", va="center", fontweight="bold")
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(len(qator)), [q[0] for q in qator]); ax.invert_yaxis()
    ax.set_xlim(min(q[2] for q in qator) - 2, max(q[1] for q in qator) + 7); ax.set_xlabel("erkinlik darajalari"); ax.set_title("dof = m(N - 1 - J) + sum f"); ax.legend(loc="upper right")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
