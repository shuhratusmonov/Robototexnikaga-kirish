"""2.8-paragraf. Xavfsizlik masofasi (2.20), PFL tezlik chegarasi (2.21)-(2.22), NIOSH (2.23)-(2.24)."""
import numpy as np
def S_min(T, K=1600.0, C=850.0): return K * T + C                # (2.20), mm
def v_pfl(F, k, mH, mR):                                         # (2.21)-(2.22)
    mu = 1 / (1 / mH + 1 / mR); return F / np.sqrt(mu * k), mu
def rwl(H, V, D, A, FM, CM, LC=23.0):                            # (2.23), sm va gradus
    return LC * (25 / H) * (1 - 0.003 * abs(V - 75)) * (0.82 + 4.5 / D) * (1 - 0.0032 * A) * FM * CM
if __name__ == '__main__':
    T = 0.10 + 0.04 + 0.35                                       # skaner, kontroller, robot to'xtash vaqti
    print('xavfsizlik masofasi %.0f mm' % S_min(T)); assert abs(S_min(T) - 1634) < 1
    v, mu = v_pfl(280.0, 75e3, 0.6, 10.0); print('keltirilgan massa %.3f kg, ruxsat etilgan tezlik %.2f m/s' % (mu, v))
    r = rwl(H=45, V=20, D=110, A=60, FM=0.45, CM=0.95); L = 15.0
    print('RWL %.2f kg, LI %.2f' % (r, L / r))                   # (2.24)
    assert L / r > 2
    print('barcha sinovlar o\'tdi')

def chizma():
    """Ruxsat etilgan tezlikning robot massasiga bog'liqligi va LI ko'rsatkichi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    mR = np.linspace(0.5, 30, 200)
    ax1.plot(mR, v_pfl(280.0, 75e3, 0.6, mR)[0]); ax1.plot(10, v, "ro", label=f"m_R = 10 kg: {v:.2f} m/s")
    ax1.set_xlabel("robotning effektiv massasi, kg"); ax1.set_ylabel("ruxsat etilgan tezlik, m/s"); ax1.legend()
    b = ax2.bar(["yuk massasi", "tavsiya etilgan\nchegara (RWL)"], [L, r], color=["tab:red", "tab:green"]); ax2.bar_label(b, fmt="%.1f")
    ax2.set_ylabel("kg"); ax2.set_title(f"LI = {L / r:.2f}")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
