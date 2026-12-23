"""11.4-paragraf. Ko'p bo'g'imli 2R robot: markazlashmagan PID (11.14), PD + gravitatsiya (11.15),
hisoblangan momentlar usuli (11.17) va model xatolari (massalar 20 % kam, 3 kg modellanmagan yuk)."""
import numpy as np
from dyn import P2R
from traj import p2r
from ctrl import sim_2r, ctrl_pid, ctrl_pdg, ctrl_ct, scaled, metrics_2r

cases = [("PID", ctrl_pid(), 0.0), ("PD+g", ctrl_pdg(), 0.0),
         ("HM", ctrl_ct(), 0.0), ("HM, model 0,8", ctrl_ct(p_model=scaled(P2R, 0.8)), 0.0),
         ("PID, 3 kg", ctrl_pid(), 3.0), ("PD+g, 3 kg", ctrl_pdg(), 3.0),
         ("HM, 3 kg", ctrl_ct(), 3.0), ("HM+I, 3 kg", ctrl_ct(Ki=2000.0), 3.0),
         ("HM, model 3 kg", ctrl_ct(p_model=p2r(3.0)), 3.0)]
res = {}
for name, c, pl in cases:
    emax, e13, tmax = metrics_2r(sim_2r(c, payload=pl))
    res[name] = (emax, e13)
    print(f"{name:15s} max|e|={emax:7.3f} grad  |e(1,3 s)|={e13:7.4f} grad"
          f"  max|tau|={tmax[0]:6.1f}; {tmax[1]:5.1f} N m")

assert res["HM"][0] < 0.02 and res["PID"][0] > 2.5 and res["PD+g"][0] > 3.0
assert abs(res["HM, model 0,8"][0] - 1.349) < 0.01
assert res["HM, 3 kg"][1] > 8.0 > res["HM+I, 3 kg"][1] > 1.5
assert res["PID, 3 kg"][1] < 0.5 and res["HM, model 3 kg"][0] < 0.02
print("barcha sinovlar o'tdi")

def chizma():
    """Kuzatish xatosi: aniq model va modellanmagan 3 kg yuk."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for name, c, pl in cases:
        if "model" in name: continue
        log = sim_2r(c, payload=pl); ax[int(pl > 0)].plot(log[:, 0], np.degrees(log[:, 5]), label=name)
    for a, nom in zip(ax, ("yuksiz (model aniq)", "3 kg modellanmagan yuk")): a.set_title(nom); a.set_xlabel("vaqt, s"); a.legend()
    ax[0].set_ylabel("|e|, grad")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
