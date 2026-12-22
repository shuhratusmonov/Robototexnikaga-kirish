"""3.9-paragraf. Jarayon FMEA: xavf ustuvorligi raqami RPN = S*O*D (3.39)."""
F = [('TCP siljishi (to\'qnashuvdan keyin)', 8, 5, 6), ('zagotovka o\'lchami tarqoqligi', 7, 6, 4),
     ('payvand simi uzatilishining uzilishi', 6, 4, 3), ('moslama qisqichi bo\'shashi', 7, 3, 7),
     ('gaz himoyasi yetishmasligi', 8, 2, 5), ('dastur versiyasi xatosi', 9, 2, 4)]
def rpn(s, o, d): return s * o * d                               # (3.39)
if __name__ == '__main__':
    R = sorted(((n, rpn(s, o, d), s) for n, s, o, d in F), key=lambda x: -x[1])
    for n, r, s in R: print(f'{n:38s} RPN = {r:4d}  S = {s}')
    yangi = rpn(8, 2, 3); print('TCP choralaridan keyin RPN =', yangi)  # avtomatik TCP tekshiruvi
    assert R[0][1] == 240 and R[1][1] == 168 and yangi == 48
    print("barcha sinovlar o'tdi")
