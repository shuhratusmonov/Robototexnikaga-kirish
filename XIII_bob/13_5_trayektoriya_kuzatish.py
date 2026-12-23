"""13.5-paragraf. Teskari aloqali boshqaruv: differensial robotning aylana trayektoriyani Kanayama
qonuni (13.11)-(13.12) bilan kuzatishi, koeffitsiyentlar ta'siri."""
import numpy as np
from mobile import track, circle_ref

ref = circle_ref(R=1.0, v=0.5)
q0 = [np.pi / 2 + 0.3, 1.3, -0.2]        # boshlang'ich xato: 0,36 m va 17 gr
out = {}
for k in ((0.5, 1.0, 1.0), (1.0, 4.0, 2.0), (2.0, 10.0, 4.0)):
    lg = track(q0, ref, 20.0, *k)
    e = np.hypot(lg[:, 4], lg[:, 5]); t1 = lg[np.argmax(e < 0.01), 0]
    out[k] = (t1, e[10000], lg[:, 7].max(), abs(lg[:, 8]).max())
    print(f"k = {k}: e(0) = {e[0]:.3f} m, e < 1 sm vaqti {t1:5.2f} s, e(10 s) = {e[10000]*1000:6.2f} mm,"
          f" v_max = {out[k][2]:.2f} m/s, |w|_max = {out[k][3]:.2f} rad/s")
assert abs(out[(1.0, 4.0, 2.0)][0] - 4.19) < 0.02 and out[(2.0, 10.0, 4.0)][2] > 1.0
assert out[(0.5, 1.0, 1.0)][0] > 14
print("barcha sinovlar o'tdi")

def chizma():
    """Koeffitsiyentlarning kuzatish yo'li va xatosiga ta'siri."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5)); b = np.linspace(0, 2 * np.pi, 200); ax1.plot(np.cos(b), np.sin(b), "k--", lw=1, label="topshiriq")
    for k in out:
        lg = track(q0, ref, 12.0, *k); ax1.plot(lg[:, 2], lg[:, 3], label=f"k = {k}"); ax2.semilogy(lg[:, 0], 1000 * np.hypot(lg[:, 4], lg[:, 5]), label=f"k = {k}")
    ax1.plot(q0[1], q0[2], "go"); ax1.set_aspect("equal"); ax1.legend(fontsize=8); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m")
    ax2.axhline(10, color="gray", ls="--", lw=1); ax2.set_ylim(0.1, 500); ax2.set_xlabel("vaqt, s"); ax2.set_ylabel("holat xatosi, mm (logarifmik)"); ax2.legend(fontsize=8)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
