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
