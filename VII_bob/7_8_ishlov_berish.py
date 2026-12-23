"""7.8-paragraf. Bikrlik va deformatsiya (7.33), detal tannarxi (7.34)."""
def deformatsiya(F, k):                                            # (7.33)
    return F / k
def tannarx(stavka, t_min, asbob, sozlash, partiya):              # (7.34)
    return stavka * t_min / 60 + asbob + sozlash / partiya
if __name__ == '__main__':
    F, T = 300.0, 0.15                     # kesish kuchi, N; dopusk maydoni, mm
    for nom, k in (('sanoat roboti', 1500.0), ('parallel kinematik stanok', 15000.0),
                   ('CNC frezer', 50000.0)):
        print(f'{nom:26s} deformatsiya {deformatsiya(F, k):.3f} mm, '
              f'F_max = {k * T / 3:.0f} N')
    c = {}
    for nom, st, t, a, s in (('robot katagi', 38.0, 9.5, 0.9, 120),
                             ("5 o'qli CNC", 95.0, 6.0, 0.7, 150)):
        c[nom] = tannarx(st, t, a, s, 200)
        print(f'{nom:14s} tannarx {c[nom]:.2f} $/dona')
    tejam = (c["5 o'qli CNC"] - c['robot katagi']) * 20000
    print(f'yillik tejam (20000 dona): {tejam:.0f} $')
    assert abs(deformatsiya(F, 1500) - 0.2) < 1e-12 and round(1500 * T / 3) == 75
    assert c['robot katagi'] < c["5 o'qli CNC"] and round(tejam) == 68667
    print("barcha sinovlar o'tdi")

def chizma():
    """Deformatsiya va tannarxning partiya hajmiga bog'liqligi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    nom, k = ["sanoat roboti", "parallel stanok", "CNC frezer"], [1500.0, 15000.0, 50000.0]
    ax1.bar_label(ax1.bar(nom, [deformatsiya(F, q) for q in k]), fmt="%.3f"); ax1.axhline(T / 3, color="tab:red", ls="--", label="ruxsat etilgan (T/3)")
    ax1.set_ylabel("deformatsiya, mm"); ax1.legend()
    p = range(5, 301)
    ax2.plot(p, [tannarx(38.0, 9.5, 0.9, 120, i) for i in p], label="robot katagi"); ax2.plot(p, [tannarx(95.0, 6.0, 0.7, 150, i) for i in p], label="5 o'qli CNC")
    ax2.set_xlabel("partiya hajmi, dona"); ax2.set_ylabel("tannarx, $/dona"); ax2.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
