"""5.8-paragraf. Siqilgan havo va elektr energiyasi xarajati, CO2 (5.34)-(5.35)."""
import numpy as np
def havo_energiya(Q_nl_min, t_ulush, soat, q_sp=0.12):           # (5.34): kVt*soat
    return Q_nl_min * 60 / 1000 * t_ulush * soat * q_sp
if __name__ == '__main__':
    soat, narx, EF = 4000, 0.09, 0.45                            # soat/yil, $/kVt*soat, kg CO2/kVt*soat
    var = {"vakuum ejektor (doimiy)": havo_energiya(180, 1.0, soat),
           "ejektor + tejash klapani": havo_energiya(180, 0.30, soat),
           'elektr vakuum nasos': 0.55 * soat * 0.70,
           'elektr ushlagich': 0.06 * soat}
    for k, E in var.items(): print(f'{k:28s} {E:8.0f} kVt*soat  {E*narx:7.0f} $  {E*EF/1000:5.2f} t CO2')   # (5.35)
    E_rob = 4462; print('robot (5.7 dan):', E_rob, 'kVt*soat', round(E_rob * narx), '$')
    assert var["vakuum ejektor (doimiy)"] > 10 * var['elektr ushlagich']
    print('barcha sinovlar o\'tdi')

def chizma():
    """Ushlagich variantlarining yillik energiya xarajati."""
    import matplotlib.pyplot as plt
    q = [E * narx for E in var.values()]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar_label(ax.barh(list(var), q, color="tab:blue"), fmt="%.0f $", padding=3); ax.invert_yaxis()
    ax.set_xlabel("yillik xarajat, $"); ax.set_xlim(0, 1.15 * max(q)); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
