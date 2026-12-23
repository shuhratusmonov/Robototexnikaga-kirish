"""2.9-paragraf. O'rganish egri chizig'i (2.25)-(2.26) va qayta tayyorlash samarasi."""
import numpy as np
def tn(t1, n, r):                                                # (2.25)-(2.26)
    return t1 * n ** np.log2(r)
def jami(t1, N, r):
    return sum(tn(t1, n, r) for n in range(1, N + 1))
if __name__ == '__main__':
    N, soat, kurs = 20, 25.0, 2400.0                             # dasturlar soni, $/soat, kurs narxi
    A = jami(16.0, N, 0.90); B = jami(10.0, N, 0.85)             # kurssiz va kurs bilan
    print('kurssiz: 20-dastur %.2f soat, jami %.0f soat' % (tn(16, N, 0.90), A))
    print('kurs bilan: 20-dastur %.2f soat, jami %.0f soat' % (tn(10, N, 0.85), B))
    tejam = (A - B) * soat; print('tejam %.0f $, kurs %.0f $, sof samara %.0f $' % (tejam, kurs, tejam - kurs))
    t40 = (jami(16.0, 40, 0.90) - jami(10.0, 40, 0.85)) * soat; print('40 ta dasturda tejam %.0f $' % t40)
    assert abs(tn(16, 8, 0.9) - 16 * 0.9 ** 3) < 1e-9 and tejam > kurs
    print("barcha sinovlar o'tdi")

def chizma():
    """O'rganish egri chiziqlari."""
    import matplotlib.pyplot as plt
    n = np.arange(1, 41)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for t1, q, nom in ((16.0, 0.90, "kurssiz"), (10.0, 0.85, "kurs bilan")):
        ax1.plot(n, tn(t1, n, q), label=nom); ax2.plot(n, np.cumsum(tn(t1, n, q)), label=nom)
    ax1.set_ylabel("bitta dasturga vaqt, soat"); ax2.set_ylabel("jami vaqt, soat")
    for ax in (ax1, ax2): ax.set_xlabel("dastur tartib raqami"); ax.set_ylim(0); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
