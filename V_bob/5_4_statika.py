"""5.4-paragraf. Ochiq zanjirlar statikasi: (5.17)-(5.21)."""
import numpy as np
from kin import fk_space, jacobian_space, jacobian_body, Ad, Tinv
from robot6 import M, S

def tau_2R_gravity(t1, t2, m, L1=0.40, L2=0.30, g=9.81):
    """(5.19): vertikal 2R uchidagi m massali yukni ushlab turish momentlari."""
    J = np.array([[-L1*np.sin(t1) - L2*np.sin(t1+t2), -L2*np.sin(t1+t2)],
                  [ L1*np.cos(t1) + L2*np.cos(t1+t2),  L2*np.cos(t1+t2)]])
    return J.T @ [0, m*g]

if __name__ == '__main__':
    for th in [(0, 0), (30, 60), (30, -60)]:
        print('2R', th, 'tau =', tau_2R_gravity(*np.radians(th), 5).round(2), 'N*m')
    assert np.allclose(tau_2R_gravity(0, 0, 5), [34.335, 14.715])
    th = np.radians([30, -60, 90, -120, -90, 0])
    T, Js = fk_space(M, S, th), jacobian_space(S, th)
    p = T[:3, 3] + 0.11 * T[:3, 2]
    f = np.array([0, 0, -50.0])
    Fs = np.r_[np.cross(p, f), f]                                      # (3.25)
    tau = Js.T @ Fs                                                    # (5.18)
    print('presslash: tau =', tau.round(2), 'N*m')
    assert np.allclose(tau, [0, 32.35, 21.72, 4.75, 0, 0], atol=0.01)
    B = [Ad(Tinv(M)) @ s for s in S]
    Jb = jacobian_body(B, th)
    fb = T[:3, :3].T @ f
    Fb = np.r_[np.cross([0, 0, 0.11], fb), fb]
    assert np.allclose(Jb.T @ Fb, tau)
    assert np.allclose(Ad(T).T @ Fs, Fb)                               # (3.27)
    tau_max = np.array([np.inf, 150, 150, 28, 28, 28])
    with np.errstate(divide='ignore'):
        f_allow = np.where(np.abs(tau) > 1e-9, 50 * tau_max / np.abs(tau), np.inf)
    print('ruxsat etilgan kuch bo\'yicha bo\'g\'imlar:', f_allow.round(0))
    assert np.argmin(f_allow) == 1 and round(f_allow.min()) == 232
    rng = np.random.default_rng(3)
    for _ in range(200):                                               # (5.17)
        t, dth, F = rng.uniform(-3, 3, 6), rng.normal(size=6), rng.normal(size=6)
        Jb = jacobian_body(B, t)
        assert np.isclose((Jb.T @ F) @ dth, F @ (Jb @ dth))
    print("barcha sinovlar o'tdi")

def chizma():
    """Presslashda bo'g'im momentlarining chegaraga nisbati."""
    import matplotlib.pyplot as plt
    ulush = 100 * np.abs(tau[1:]) / tau_max[1:]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar_label(ax.bar([f"{i}-bo'g'im" for i in range(2, 7)], ulush, color="tab:blue"), fmt="%.1f")
    ax.set_ylabel("chegaraning ulushi, %"); ax.set_title("50 N presslash kuchida (1-bo'g'im yuklanmagan)")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
