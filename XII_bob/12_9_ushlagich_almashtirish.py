"""12.9-paragraf. Ko'p nomenklaturali katakda ushlagichni almashtirish: qo'lda almashtirish,
tez ulanadigan (SMED) moslamalar, avtomatik asbob almashtirgich va universal ushlagich variantlarini
yillik xarajat va qoplanish bo'yicha taqqoslash (12.20)."""
N_ch = 25 * 48                   # yiliga almashtirishlar soni (haftasiga 25, 48 hafta)
cost_h = 250.0                   # liniya to'xtashining soat narxi, $
cycles = 1.2e6                   # yillik sikllar
#        investitsiya $, bitta almashtirish (s), qo'shimcha sikl vaqti (s)
opts = {"qo'lda (bolt bilan)": (0.0, 720.0, 0.0),
        "tez ulanadigan (SMED)": (3_000.0, 240.0, 0.0),
        "avtomatik almashtirgich": (6_000 + 6 * 1_200 + 2_000, 15.0, 0.0),
        "universal ushlagich": (14_000.0, 0.0, 0.5)}
base = N_ch * 720 / 3600 * cost_h
res = {}
for k, (I, t, dt) in opts.items():
    C = N_ch * t / 3600 * cost_h + cycles * dt / 3600 * cost_h      # (12.20)
    pb = I / (base - C) * 12 if base > C and I > 0 else float('nan')
    res[k] = (C, pb)
    print(f"{k:24s} I = {I:7.0f} $, yillik to'xtash/sikl xarajati {C:8.0f} $, qoplanish {pb:5.1f} oy")
assert abs(base - 60_000) < 1e-6 and abs(res["avtomatik almashtirgich"][0] - 1250) < 1e-6
assert abs(res["avtomatik almashtirgich"][1] - 3.10) < 0.01 and res["universal ushlagich"][0] > base * 0.69
print("barcha sinovlar o'tdi")

def chizma():
    """Variantlar bo'yicha yillik xarajat va investitsiya."""
    import matplotlib.pyplot as plt
    nom = [k.replace(" ", "\n", 1) for k in opts]; x = range(len(nom)); fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar_label(ax.bar([i - 0.2 for i in x], [res[k][0] / 1000 for k in opts], 0.4, label="yillik xarajat"), fmt="%.1f"); ax.bar_label(ax.bar([i + 0.2 for i in x], [o[0] / 1000 for o in opts.values()], 0.4, label="investitsiya"), fmt="%.1f")
    ax.set_xticks(list(x)); ax.set_xticklabels(nom, fontsize=8); ax.set_ylabel("ming $"); ax.legend(); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
