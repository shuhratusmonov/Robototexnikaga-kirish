"""Robototexnikaga kirish darsligi, 1.3-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def joint_drive(n_motor_rpm, tau_motor, i, eta, bits, L):
    """Bo'g'im yuritmasi zanjirining tavsiflari, (1.6)-(1.8)."""
    w_d = 2*np.pi*n_motor_rpm/60           # rad/s
    w_b = w_d / i                            # bo'g'im tezligi
    tau_b = i * eta * tau_motor              # bo'g'im momenti
    dth = 2*np.pi / (2**bits * i)            # burchak diskretligi, rad
    return {"w_b": w_b, "v": w_b*L, "tau_b": tau_b,
            "dth_deg": np.degrees(dth), "ds_um": L*dth*1e6}

r = joint_drive(3000, 1.3, 100, 0.80, 20, 0.80)
print(f"w_b = {r['w_b']:.4f} rad/s, v = {r['v']:.4f} m/s, "
      f"tau_b = {r['tau_b']:.1f} N*m")
print(f"dtheta = {r['dth_deg']:.3e} grad, ds = {r['ds_um']:.4f} mkm")

assert np.isclose(np.degrees(r["w_b"]), 180.0)
assert np.isclose(r["tau_b"], 104.0)
# Uzatmasiz (i = 1) holatda 12 razryadli enkoder: 360/4096 gradus
assert np.isclose(joint_drive(3000, 1, 1, 1, 12, 1)["dth_deg"], 360/4096)
print("barcha sinovlar o'tdi")
