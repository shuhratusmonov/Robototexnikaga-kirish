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

def chizma():
    """Uzatish soni va enkoder razryadining ta'siri."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    i = np.linspace(20, 200, 181); d = joint_drive(3000, 1.3, i, 0.80, 20, 0.80)
    ax1.plot(i, d["tau_b"], color="tab:blue"); ax1.set_xlabel("uzatish soni i"); ax1.set_ylabel("bo'g'im momenti, N*m", color="tab:blue")
    ax = ax1.twinx(); ax.plot(i, np.degrees(d["w_b"]), "--", color="tab:orange"); ax.set_ylabel("bo'g'im tezligi, grad/s", color="tab:orange")
    ax1.axvline(100, color="gray", ls=":"); ax1.plot(100, r["tau_b"], "o", color="tab:blue"); ax.plot(100, np.degrees(r["w_b"]), "o", color="tab:orange")
    ax1.set_title(f"i = 100: {r['tau_b']:.0f} N*m va {np.degrees(r['w_b']):.0f} grad/s"); ax1.grid(alpha=0.3)
    b = np.arange(10, 24)
    for n, c in ((1, "tab:red"), (100, "tab:green")):
        ax2.semilogy(b, [joint_drive(3000, 1.3, n, 0.80, int(k), 0.80)["ds_um"] for k in b], "o-", color=c, label=f"i = {n}")
    ax2.axhline(20, color="gray", ls="--", label="20 mkm")
    ax2.set_xlabel("enkoder razryadi, bit"); ax2.set_ylabel("0,8 m dagi eng kichik qadam, mkm"); ax2.set_title("enkoder aniqligi (logarifmik)"); ax2.legend(); ax2.grid(alpha=0.3, which="both")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
