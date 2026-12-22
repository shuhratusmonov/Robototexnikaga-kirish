"""10.3-paragraf. Graf va daraxtlarda qidirish: Deykstra va A* (10.8)-(10.10)."""
import numpy as np
from plan import astar

def demo_grid():
    """Tekislikdagi 40x40 to'r: L-simon devor."""
    occ = np.zeros((40, 40), bool); occ[25, 5:35] = True; occ[10:26, 34] = True
    return occ

if __name__ == '__main__':
    occ = demo_grid(); s, g = (5, 20), (35, 20)
    out = {}
    for w, name in ((0, 'Deykstra'), (1, 'A*'), (2, 'vaznli A* (w=2)')):
        p, ne, c = astar(occ, s, g, w=w); out[w] = (ne, round(c, 3))
        print(f'{name:16s}: ochilgan tugunlar {ne:4d}, yo\'l narxi {c:.3f}')
    assert out[0][1] == out[1][1]                  # A* ham optimal
    assert out[1][0] < out[0][0] and out[2][1] >= out[1][1]
    p4, _, c4 = astar(occ, s, g, conn=4); print("4 qo'shnili to'r: narx", c4); assert c4 > out[1][1]
    print("barcha sinovlar o'tdi")
