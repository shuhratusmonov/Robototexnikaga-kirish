"""Robototexnikaga kirish darsligi, 2.2-paragraf.
To'liq dastur: hisoblash va sinovlar."""
def gruebler(m, N, joints):
    """Gryubler formulasi (2.2). joints - bo'g'imlar erkinlik darajalari ro'yxati."""
    return m * (N - 1 - len(joints)) + sum(joints)

F = {"R": 1, "P": 1, "H": 1, "C": 2, "U": 2, "S": 3}
cases = {
    "6R sanoat roboti":        (6, 7,  ["R"] * 6),
    "SCARA (RRPR)":            (6, 5,  list("RRPR")),
    "To'rt zvenoli mexanizm":  (3, 4,  ["R"] * 4),
    "3xRPR":                   (3, 8,  list("RPR") * 3),
    "Besh zvenoli mexanizm":   (3, 5,  ["R"] * 5),
    "Styuart-Goff (6xUPS)":    (6, 14, list("UPS") * 6),
}
for name, (m, N, js) in cases.items():
    print(f"{name:24s} dof = {gruebler(m, N, [F[j] for j in js])}")

# Sinov: ochiq zanjirda dof bo'g'imlar erkinligi yig'indisiga teng
assert gruebler(6, 4, [1, 2, 3]) == 6
# 2.4-misol, ikki parallel relsdagi karetka: formula -1 beradi (haqiqiysi 1)
assert gruebler(3, 2, [1, 1]) == -1
print("barcha sinovlar o'tdi")

def chizma():
    """Gryubler formulasining ikki hadi va natijasi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    qator = []
    for nom, (m, N, js) in cases.items():
        f = [F[j] for j in js]; qator.append((nom, sum(f), m*(N - 1 - len(f))))
    for k, (nom, f, t) in enumerate(qator):
        ax.barh(k + 0.18, f, 0.34, color="tab:blue", label="bo'g'imlar erkinligi: sum f" if k == 0 else None)
        ax.barh(k - 0.18, t, 0.34, color="tab:red", label="m(N - 1 - J)" if k == 0 else None)
        ax.text(max(f, t, 0) + 0.6, k, f"dof = {f + t}", va="center", fontweight="bold")
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(len(qator)), [q[0] for q in qator]); ax.invert_yaxis()
    ax.set_xlim(min(q[2] for q in qator) - 2, max(q[1] for q in qator) + 7); ax.set_xlabel("erkinlik darajalari"); ax.set_title("dof = m(N - 1 - J) + sum f"); ax.legend(loc="upper right")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
