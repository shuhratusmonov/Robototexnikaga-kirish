"""11.7-paragraf. Pozitsiyalash jarayonining qobiliyati: yuk massasi N(2; 0,3) kg tarqoq,
modelda 2 kg. Harakat tugagandan tc s o'tib ishchi organ xatosi (mm), USL = 0,5 mm,
Cpk = (USL - mu) / (3 sigma) (11.30). PD+g, HM va HM + integral taqqoslanadi."""
import numpy as np
from traj import p2r
from ctrl import sim_2r, ctrl_pdg, ctrl_ct, fk, QB

TC = np.arange(0.10, 0.501, 0.05); USL = 0.5
def ee_err(log):
    t = log[:, 0]; k = np.searchsorted(t, 1.0 + TC)
    return np.array([np.linalg.norm(fk(QB - log[i, 1:3]) - fk(QB)) * 1000 for i in k])

rng = np.random.default_rng(1); ms = rng.normal(2.0, 0.3, 30)
ctrls = {"PD+g": lambda: ctrl_pdg(p_model=p2r(2.0)),
         "HM": lambda: ctrl_ct(p_model=p2r(2.0)),
         "HM+I": lambda: ctrl_ct(p_model=p2r(2.0), Ki=2000.0)}
cpk = {}
for name, mk in ctrls.items():
    R = np.array([ee_err(sim_2r(mk(), payload=m)) for m in ms])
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
