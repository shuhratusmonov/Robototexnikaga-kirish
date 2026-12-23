"""8.6-paragraf. URDF tekshiruvi, yuritma modeli, ishqalanish va elastik bo'g'im (8.45)-(8.50)."""
import numpy as np, os, xml.etree.ElementTree as ET
from dyn import lagrange_2r

def urdf_check(path):
    """8.7-jadval mezonlari bo'yicha URDF dinamik parametrlarini tekshirish."""
    r = ET.parse(path).getroot(); out = []
    for ln in r.findall('link'):
        ine = ln.find('inertial')
        if ine is None: continue
        m = float(ine.find('mass').get('value')); a = ine.find('inertia').attrib
        I = np.array([[float(a['ixx']), float(a['ixy']), float(a['ixz'])], [float(a['ixy']), float(a['iyy']), float(a['iyz'])], [float(a['ixz']), float(a['iyz']), float(a['izz'])]])
        ev = np.sort(np.linalg.eigvalsh(I))
        ok = m > 0 and ev[0] > 0 and ev[0] + ev[1] >= ev[2] - 1e-9
        out.append((ln.get('name'), m, ok))
    return out

def friction(dq, tc=4.0, ts=5.0, vs=0.05, b=2.0):
    """(8.48): Kulon + Stribek + qovushqoq ishqalanish."""
    return (tc + (ts - tc) * np.exp(-(dq / vs) ** 2)) * np.sign(dq) + b * dq

def flex_step(k=2e4, Jl=2.89, Jr=1.2, tau=10.0, T=0.4, dt=1e-5):
    """(8.49): ikki massali modelning pog'onali momentga javobi (simplektik Eyler)."""
    ql = qm = wl = wm = 0.0; out = []
    for i in range(int(T / dt)):
        s = k * (qm - ql)
        wl += dt * s / Jl; wm += dt * (tau - s) / Jr
        ql += dt * wl; qm += dt * wm; out.append((i * dt, qm, ql))
    return np.array(out)

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    for name, m, ok in urdf_check(os.path.join(here, '2r_robot.urdf')):
        print('%s: m = %.1f kg, tekshiruv: %s' % (name, m, "to'g'ri" if ok else 'XATO')); assert ok
    M, c, g = lagrange_2r(np.radians([30, 45]), [2, 0])
    Jm, G, eta, tc, b, dq, ddq = 1.2e-4, 100, 0.85, 4.0, 2.0, 2.0, 10.0
    t_link = M[0, 0] * ddq + c[0] + g[0]
    t_rot, t_f = G**2 * Jm * ddq, tc + b * dq                                          # (8.47)
    t_m = (t_link + t_f) / (eta * G) + Jm * G * ddq                                     # (8.52)
    f0 = np.sqrt(2e4 * (M[0, 0] + G**2 * Jm) / (M[0, 0] * G**2 * Jm)) / (2 * np.pi)     # (8.50)
    print(f'zvenolar {t_link:.2f}, rotor {t_rot:.1f}, ishqalanish {t_f:.1f} N*m; dvigatel {t_m:.3f} N*m, {G*dq*60/2/np.pi:.0f} ayl/min; f0 = {f0:.1f} Hz')
    assert np.isclose(t_link, 69.67, atol=0.01) and np.isclose(t_m, 1.034, atol=1e-3) and np.isclose(f0, 24.4, atol=0.05)
    for t2 in (0, 180):                                                                 # J_L oralig'i
        m11 = lagrange_2r(np.radians([0, t2]), [0, 0])[0][0, 0]; print(f'theta2 = {t2}: m11 = {m11:.3f}, + rotor = {m11 + 1.2:.3f}')
    assert np.isclose(friction(1e-4), 5.0, atol=0.01) and np.isclose(friction(2.0), 8.0, atol=1e-6)
    X = flex_step(); ql = X[:, 2]; zc = np.where(np.diff(np.sign(np.diff(ql - X[:, 1]))))[0]
    f_sim = 1 / (2 * np.mean(np.diff(X[zc, 0]))); print(f'simulyatsiyadagi tebranish chastotasi {f_sim:.1f} Hz')
    assert abs(f_sim - 24.4) < 0.5
    print("barcha sinovlar o'tdi")

def chizma():
    """Ishqalanish egri chizig'i va elastik bo'g'imning tebranishi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    w = np.linspace(1e-4, 1, 500); ax1.plot(w, friction(w), color="tab:blue"); ax1.plot(-w, friction(-w), color="tab:blue")
    ax1.plot(w, 4 + 2 * w, "--", color="gray", label="Stribek effektisiz"); ax1.plot(-w, -4 - 2 * w, "--", color="gray")
    ax1.set_xlabel("bo'g'im tezligi, rad/s"); ax1.set_ylabel("ishqalanish momenti, N·m"); ax1.legend()
    ax2.plot(1e3 * X[:, 0], 1e3 * (X[:, 1] - X[:, 2])); ax2.set_xlim(0, 200)
    ax2.set_xlabel("vaqt, ms"); ax2.set_ylabel("elastik buralish, mrad"); ax2.set_title(f"tebranish chastotasi {f_sim:.1f} Hz")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
