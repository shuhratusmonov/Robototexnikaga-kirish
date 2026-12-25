# «Robototexnikaga kirish» darsligi: dasturlar

«Robototexnikaga kirish» fani darsligidagi Python kodlarining to'liq matnlari. Har bir bob uchun alohida papka. Kitobdagi QR kodlar shu fayllarga olib boradi.

| Papka | Bob |
|---|---|
| `I_bob/` | I bob. Robototexnikaga umumiy nazar |
| `II_bob/` | II bob. Konfiguratsiyalar fazosi |
| `III_bob/` | III bob. Qattiq jism harakati |
| `IV_bob/` | IV bob. To'g'ri kinematika |
| `V_bob/` | V bob. Tezliklar kinematikasi va statika |
| `VI_bob/` | VI bob. Teskari kinematika |
| `VII_bob/` | VII bob. Yopiq zanjirlar kinematikasi |
| `VIII_bob/` | VIII bob. Ochiq kinematik zanjirlar dinamikasi (`dyn.py` moduli, `2r_robot.urdf`) |
| `IX_bob/` | IX bob. Trayektoriyalarni hosil qilish (`traj.py` moduli: vaqt masshtablari, trapetsiya/S-profil, splayn, TOPP-RA) |
| `X_bob/` | X bob. Harakatni rejalashtirish (`plan.py` moduli: to'qnashuvni aniqlash, A*, RRT, RRT-Connect, PRM, potensial maydon, silliqlash) |
| `XI_bob/` | XI bob. Robotlarni boshqarish (`ctrl.py` moduli: xatolik dinamikasi, PID, PD + gravitatsiya, hisoblangan momentlar, vazifalar fazosi, kuch, impedans va admittans) |
| `XII_bob/` | XII bob. Ushlash va manipulyatsiya (`grasp.py` moduli: kontakt holatlari, kuch vintlari, shakl va kuch bo'yicha qamrash, ishqalanish konusi, epsilon ko'rsatkichi, ushlash kuchi, itarish va statika) |
| `XIII_bob/` | XIII bob. G'ildirakli mobil robotlar (`mobile.py` moduli: omni/mekanum kinematika, differensial robot va avtomobil, Li qavsi, Dubins yo'llari, Kanayama kuzatish, odometriya, mobil manipulyator) |
| `colab/` | Interaktiv Colab daftarlari (har bobga 2 ta, slayderli simulyatsiya) |

Ishga tushirish: Python 3.9+ va NumPy kerak, III bob uchun SciPy ham; rasmlar uchun ixtiyoriy Matplotlib (`pip install numpy scipy matplotlib`; ixtiyoriy: `modern_robotics`).

```
cd IV_bob
python 4_1_tekis_3R.py
```

Har bir dastur natijalardan keyin `barcha sinovlar o'tdi` deb chiqaradi. 117 dasturning hammasi natijani grafikda ham ko'rsatadi (ko'pchiligida `chizma()` funksiyasi). Rasm oynasi yopilgach dastur tugaydi. Matplotlib o'rnatilmagan bo'lsa, dastur rasmsiz ishlayveradi.

`IV_bob/4_a_silindrik.py` paragraf dasturi emas, 4-amaliy mashg'ulot namunasi: silindrik robot PoE va URDF bo'yicha.

Har bir bobdagi `n_7`…`n_9` fayllar sanoat menejmenti paragraflariga tegishli (iqtisodiy baho, OEE, FMEA, LCC, joylashuv, quvvat va h.k.).

Colab daftarlari: `colab/<bob>/<fayl>.ipynb`; kitobdagi Colab QR kodlari shu fayllarni Google Colab'da ochadi.
