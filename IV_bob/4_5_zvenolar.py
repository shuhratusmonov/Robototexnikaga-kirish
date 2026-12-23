"""4.5. Robot zvenolari holati, uzunlik xatosining ta'siri, xavfsizlik masofasi."""
import numpy as np
from kin import exp6, fk_space, screw_rev

W1, W2, L1, L2, H1, H2 = 0.109, 0.082, 0.425, 0.392, 0.089, 0.095
def model(L1=L1, L2=L2):
    M = np.array([[-1, 0, 0, L1 + L2], [0, 0, 1, W1 + W2], [0, 1, 0, H1 - H2], [0, 0, 0, 1.0]])
    S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_rev([0, 1, 0], [0, 0, H1]),
         screw_rev([0, 1, 0], [L1, 0, H1]), screw_rev([0, 1, 0], [L1 + L2, 0, H1]),
         screw_rev([0, 0, -1], [L1 + L2, W1, 0]), screw_rev([0, 1, 0], [L1 + L2, 0, H1 - H2])]
    return M, S
M, S = model()
th = np.radians([30, -60, 90, -120, -90, 0])
def point(k, q):                                   # (4.17): T_{s,k} = e^{[S1]th1}...e^{[Sk]thk} M_k
    T = np.eye(4)
    for i in range(k): T = T @ exp6(S[i], th[i])
    return (T @ np.r_[q, 1])[:3]
P = {"yelka": point(1, [0, 0, H1]), "tirsak": point(2, [L1, 0, H1]), "bilak": point(3, [L1 + L2, 0, H1])}
for k, v in P.items(): print(k, np.round(v, 4))
assert np.allclose(P["tirsak"], [0.1840, 0.1062, 0.4571], atol=1e-4)
assert np.allclose(P["bilak"], [0.4780, 0.2760, 0.2611], atol=1e-4)
assert np.isclose(np.linalg.norm(P["tirsak"] - P["yelka"]), L1)       # zveno uzunligi saqlanadi
# L1 ga 1 mm xato: asbob markaziy nuqtasi qanchaga siljiydi?
Me, Se = model(L1 + 0.001)
e = fk_space(Me, Se, th)[:3, 3] - fk_space(M, S, th)[:3, 3]
print("TCP xatosi, mm:", np.round(e * 1000, 3), np.linalg.norm(e) * 1000)
assert np.isclose(np.linalg.norm(e), 0.001)
# Xavfsizlik masofasi S = K*T + D_DS (+Z): ISO 13855:2024 tuzilishida
T_sys = 0.020 + 0.300; D_DS = 0.128                      # s; m (masala sharti)
S1 = 2.000 * T_sys + D_DS                                 # K = 2000 mm/s
S2 = max(1.600 * T_sys + D_DS, 0.500) if S1 > 0.500 else S1
print(f"S = {S1*1000:.0f} mm -> {S2*1000:.0f} mm")
assert np.isclose(S2, 0.640)
print("barcha sinovlar o'tdi")

def chizma():
    """Robotning fazodagi sxematik holati."""
    import matplotlib.pyplot as plt
    Q = np.array([[0, 0, 0], P["yelka"], P["tirsak"], P["bilak"], fk_space(M, S, th)[:3, 3]])
    fig = plt.figure(figsize=(6.5, 6)); ax = fig.add_subplot(projection="3d")
    ax.plot(*Q.T, "o-", color="tab:blue", lw=5, mfc="black", mec="black")
    ax.plot(Q[:, 0], Q[:, 1], 0*Q[:, 2], color="lightgray", lw=3)
    for q, nom in zip(Q, ("asos", "yelka", "tirsak", "bilak", "TCP")): ax.text(*(q + [0.02, 0.02, 0.02]), nom)
    ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_zlabel("z, m")
    ax.set_xlim(0, 0.6); ax.set_ylim(-0.1, 0.5); ax.set_zlim(0, 0.6)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
