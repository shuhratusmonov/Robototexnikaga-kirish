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
