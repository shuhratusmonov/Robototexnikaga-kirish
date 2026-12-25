"""11.7-paragraf. Pozitsiyalash jarayonining qobiliyati: yuk massasi N(2; 0,3) kg tarqoq,
modelda 2 kg. Harakat tugagandan tc s o'tib ishchi organ xatosi (mm), USL = 0,5 mm,
Cpk = (USL - mu) / (3 sigma) (11.30). PD+g, HM va HM + integral taqqoslanadi.
30 ta yuk bitta massivda birga modellashtiriladi: ctrl.sim_2r ni 90 marta chaqirishdan ancha tez, natija bir xil."""
import numpy as np
from traj import p2r
from ctrl import sim_2r, ctrl_pdg, ctrl_ct, fk, ref_2r, QA, QB
from dyn import lagrange_2r

TC = np.arange(0.10, 0.501, 0.05); USL = 0.5
K_TC = np.searchsorted(np.arange(1600) * 1e-3 + 1e-3, 1.0 + TC)          # sim_2r dagi vaqt o'qi

def sim_hamma(ms, qonun, m_model=2.0, Ki=0.0, wn=20.0, T=1.6, dt=1e-3):
    """sim_2r ning o'zi (RK4), lekin massasi har xil n ta robot birga. Qaytaradi: xato e, (qadam, 2, n)."""
    n = len(ms); p, pm = p2r(ms), p2r(np.full(n, m_model)); N = int(T / dt)
    ustun = lambda a: np.asarray(a, float)[:, None]
    th = np.repeat(ustun(QA), n, 1); dth, ei = np.zeros((2, n)), np.zeros((2, n)); E = np.empty((N, 2, n))
    def f(th, dth, tau):                                           # M ddth = tau - c - g, 2x2 tenglama
        M, c, g = lagrange_2r(th, dth, p); (a, b), (_, d) = M; r1, r2 = tau - c - g; D = a * d - b * b
        return np.array([d * r1 - b * r2, a * r2 - b * r1]) / D
    ref = ref_2r(0.0)
    for k in range(N):
        thd, dthd, ddthd = map(ustun, ref); e, de = thd - th, dthd - dth
        M, c, g = lagrange_2r(th, dth, pm)
        if qonun == "PD+g": tau = ustun([480, 100]) * e + ustun([72, 15]) * de + g             # (11.15)
        else: tau = np.einsum('ijn,jn->in', M, ddthd + 2*wn*de + wn**2*e + Ki*ei) + c + g      # (11.17)
        k1 = f(th, dth, tau); v2 = dth + dt/2*k1; k2 = f(th + dt/2*dth, v2, tau)
        v3 = dth + dt/2*k2; k3 = f(th + dt/2*v2, v3, tau); v4 = dth + dt*k3; k4 = f(th + dt*v3, v4, tau)
        th = th + dt/6*(dth + 2*v2 + 2*v3 + v4); dth = dth + dt/6*(k1 + 2*k2 + 2*k3 + k4)
        ei = ei + (thd - th) * dt; ref = ref_2r((k + 1) * dt); E[k] = ustun(ref[0]) - th
    return E

def ee_err(E):
    """Ishchi organ xatosi, mm: (yuk, kutish vaqti)."""
    return np.array([np.linalg.norm(fk(QB[:, None] - E[i]) - fk(QB[:, None]), axis=0) * 1000 for i in K_TC]).T

rng = np.random.default_rng(1); ms = rng.normal(2.0, 0.3, 30)
ctrls = {"PD+g": dict(qonun="PD+g"), "HM": dict(qonun="HM"), "HM+I": dict(qonun="HM", Ki=2000.0)}
# tez hisob ctrl.sim_2r bilan bir xil natija beradimi?
for c, kw in ((ctrl_pdg(p_model=p2r(2.0)), ctrls["PD+g"]), (ctrl_ct(p_model=p2r(2.0), Ki=2000.0), ctrls["HM+I"])):
    assert np.allclose(sim_2r(c, T=0.3, payload=ms[0])[:, 1:3], sim_hamma(ms[:1], T=0.3, **kw)[:, :, 0], atol=1e-12)
cpk = {}
for name, kw in ctrls.items():
    R = ee_err(sim_hamma(ms, **kw))
    mu, sd = R.mean(0), R.std(0, ddof=1); cpk[name] = (USL - mu) / (3 * sd)
    print(name.ljust(5), " ".join(f"{c:6.2f}" for c in cpk[name]))
print("tc, s:", " ".join(f"{t:6.2f}" for t in TC))
ok = TC[np.argmax(cpk["HM+I"] >= 1.33)]
print(f"HM+I uchun Cpk >= 1,33 bo'ladigan eng kichik kutish vaqti: {ok:.2f} s")
assert np.all(cpk["PD+g"] < 0) and np.all(cpk["HM"] < 0)
assert abs(ok - 0.40) < 1e-9 and cpk["HM+I"][-1] > 5
print("barcha sinovlar o'tdi")

def chizma():
    """Kutish vaqtining jarayon qobiliyatiga ta'siri."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in cpk: ax.plot(TC, cpk[name], "o-", label=name)
    ax.axhline(1.33, color="tab:red", ls="--", label="talab Cpk = 1,33"); ax.axvline(ok, color="gray", ls=":")
    ax.set_xlabel("harakatdan keyingi kutish vaqti, s"); ax.set_ylabel("Cpk"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
