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
# Ortiqcha bog'li parallelogramm: formula 0 beradi (haqiqiysi 1)
assert gruebler(3, 5, [1] * 6) == 0
print("barcha sinovlar o'tdi")
