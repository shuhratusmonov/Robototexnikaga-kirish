"""10.1-paragraf. Rejalashtirish masalasi va rejalashtirgich xossalari: rezolyutsiya bo'yicha
to'liqlik. Bir xil masala turli to'r qadamlarida yechiladi; qo'pol to'rda yo'l topilmaydi."""
import numpy as np
from plan import OBS, Q0, Q1, cspace_grid, astar, free

def solve(n, safe=True):
    th, occ = cspace_grid(OBS, n, safe)
    i0 = tuple(np.argmin(abs(th[:, None] - Q0), 0)); i1 = tuple(np.argmin(abs(th[:, None] - Q1), 0))
    p, ne, c = astar(occ, i0, i1)
    return p is not None, ne, c * (th[1] - th[0])

if __name__ == '__main__':
    assert free(Q0, OBS)[0] and free(Q1, OBS)[0]
    res = {}
    for n in (31, 91, 181, 361):
        ok, ne, L = solve(n); res[n] = ok
        print(f"to'r {n}x{n} (qadam {360/(n-1):.1f} gradus): yo'l {'topildi' if ok else 'topilmadi'}, "
              f"ochilgan tugunlar {ne}, uzunlik {L:.3f} rad")
    assert res == {31: False, 91: False, 181: False, 361: True}
    print("barcha sinovlar o'tdi")
