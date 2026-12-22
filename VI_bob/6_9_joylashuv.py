"""6.9-paragraf. Uchastka joylashuvi: material oqimi xarajati (6.34)."""
import numpy as np, itertools
FT = np.array([[0, 40, 10, 0], [0, 0, 35, 15], [5, 0, 0, 45], [0, 0, 0, 0]])   # smenadagi tashishlar: ombor, kesish, robot katagi, qadoqlash
def xarajat(pos, c=0.02):                                          # (6.34): sum f_ij d_ij c
    P = np.array(pos, float); D = np.abs(P[:, None, :] - P[None, :, :]).sum(-1)   # to'g'ri burchakli masofa, m
    return c * (FT * D).sum()
JOY = [(0, 0), (12, 0), (24, 0), (12, 10)]                         # to'rtta joy, m
if __name__ == '__main__':
    hozir = xarajat([JOY[i] for i in (1, 0, 3, 2)])
    best = min(itertools.permutations(range(4)), key=lambda p: xarajat([JOY[i] for i in p]))
    yangi = xarajat([JOY[i] for i in best])
    print('hozirgi: %.1f $/smena; eng yaxshi %s: %.1f $/smena; yillik tejam %.0f $' % (hozir, best, yangi, (hozir - yangi) * 500))
    assert abs(hozir - 55.0) < 1e-9 and abs(yangi - 45.6) < 1e-9
    print("barcha sinovlar o'tdi")
