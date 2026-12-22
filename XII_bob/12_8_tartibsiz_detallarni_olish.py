"""12.8-paragraf. Konteynerdan tartibsiz detallarni olish (bin picking): bir urinishdagi ushlash
muvaffaqiyati p ning kutilgan sikl vaqtiga (12.19), taktga va investitsiyaning qoplanishiga ta'siri."""
import numpy as np

t0, tr, ti, takt = 5.5, 3.0, 60.0, 6.0      # asosiy sikl, qayta urinish, operator aralashuvi, takt (s)
I, save, mnt = 150_000.0, 2 * 24_000.0, 8_000.0   # investitsiya, 2 operator ish haqi, xizmat ($/yil)
res = {}
for p in (0.80, 0.90, 0.95, 0.99):
    T = t0 + (1 / p - 1) * tr + (1 - p)**3 * ti          # (12.19): 3 ta ketma-ket xatoda aralashuv
    ok = T <= takt
    res[p] = (T, ok)
    pb = I / (save - mnt) if ok else float('inf')
    print(f"p = {p:.2f}: T = {T:5.2f} s, takt {'bajariladi' if ok else 'BAJARILMAYDI'},"
          f" qoplanish {pb:.2f} yil")
# taktni ta'minlaydigan eng kichik p
ps = np.linspace(0.5, 1.0, 50001)
T = t0 + (1 / ps - 1) * tr + (1 - ps)**3 * ti
p_min = ps[np.argmax(T <= takt)]
print(f"takt uchun eng kichik muvaffaqiyat ehtimoli p* = {p_min:.3f}")
assert abs(res[0.80][0] - 6.73) < 0.01 and abs(res[0.99][0] - 5.53) < 0.01
assert abs(p_min - 0.882) < 0.002 and not res[0.80][1] and res[0.90][1]
print("barcha sinovlar o'tdi")
