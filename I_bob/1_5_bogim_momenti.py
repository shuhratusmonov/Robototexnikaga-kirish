"""Robototexnikaga kirish darsligi, 1.5-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

G = 9.81

def arm_torque(theta, theta_dd, m_link, m_load, L):
    """Bir bo'g'imli manipulyator: teskari dinamika (1.15)-(1.16)."""
    I = m_link*L**2/3 + m_load*L**2
    tau_g = (m_link*L/2 + m_load*L) * G * np.cos(theta)
    return I*theta_dd + tau_g, I

for th_deg, th_dd in [(0, 0), (60, 0), (0, 5)]:
    tau, I = arm_torque(np.radians(th_deg), th_dd, 4.0, 2.0, 0.60)
    print(f"theta = {th_deg:2d} grad, theta_dd = {th_dd} rad/s^2: "
          f"tau = {tau:.2f} N*m")
print(f"I = {I:.2f} kg*m^2, dvigatel momenti = {tau/(100*0.85):.3f} N*m")

# Sinovlar: vertikal holatda og'irlik momenti nolga teng;
# yuksiz bir jinsli sterjen uchun I = m L^2 / 3
assert np.isclose(arm_torque(np.pi/2, 0, 4.0, 2.0, 0.6)[0], 0.0)
assert np.isclose(arm_torque(0, 1.0, 3.0, 0.0, 1.0)[1], 1.0)
print("barcha sinovlar o'tdi")

def chizma():
    """Bo'g'im momentining burchakka bog'liqligi."""
    import matplotlib.pyplot as plt
    th = np.linspace(-90, 90, 181)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for th_dd in (0, 5):
        ax.plot(th, arm_torque(np.radians(th), th_dd, 4.0, 2.0, 0.60)[0], label=f"tezlanish {th_dd} rad/s²")
    for th_deg, th_dd in [(0, 0), (60, 0), (0, 5)]:
        ax.plot(th_deg, arm_torque(np.radians(th_deg), th_dd, 4.0, 2.0, 0.60)[0], "ro")
    ax.set_xlabel("theta, grad (0 - gorizontal)"); ax.set_ylabel("moment, N·m"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
