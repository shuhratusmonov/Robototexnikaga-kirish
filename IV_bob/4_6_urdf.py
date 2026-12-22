"""4.6. URDF faylidan to'g'ri kinematika: bo'g'imlar zanjiri va PoE ni taqqoslash."""
import numpy as np, xml.etree.ElementTree as ET, pathlib
from kin import exp6, fk_space, screw_rev

def rpy(r, p, y):                           # URDF: qo'zg'almas o'qlar, avval x, so'ng y, z
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
def origin(j):
    o = j.find("origin"); T = np.eye(4)
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    return T
root = ET.parse(pathlib.Path(__file__).with_name("robot_3R.urdf")).getroot()
joints = root.findall("joint")              # bu faylda zanjir tartibida yozilgan
def fk_urdf(th):                            # (4.21): T = П T_origin,i * Rot(axis_i, th_i)
    T = np.eye(4); k = 0
    for j in joints:
        T = T @ origin(j)
        if j.get("type") in ("revolute", "continuous"):
            a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            T = T @ exp6(np.r_[a, 0, 0, 0], th[k]); k += 1
    return T
# URDF dan PoE parametrlari: nol holatda bo'g'im tizimlari (4.22)
T = np.eye(4); S = []
for j in joints:
    T = T @ origin(j)
    if j.get("type") != "fixed":
        a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        S.append(screw_rev(T[:3, :3] @ a, T[:3, 3]))
M = T
print("M =\n", np.round(M, 3)); print("S =\n", np.round(np.array(S), 3))
th = np.radians([30, 45, -45])
assert np.allclose(fk_urdf(th), fk_space(M, S, th))
assert np.allclose(fk_urdf(th)[:3, 3], [0.5107, 0.5398, 0.22], atol=1e-4)
lim = [(float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))) for j in joints if j.find("limit") is not None]
assert all(lo <= t <= hi for t, (lo, hi) in zip(th, lim))
print("barcha sinovlar o'tdi")
