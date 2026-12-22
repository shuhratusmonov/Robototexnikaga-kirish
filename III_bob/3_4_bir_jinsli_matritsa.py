"""Robototexnikaga kirish darsligi, 3.4-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def RpToTrans(R, p):                       # (3.15)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T

def TransInv(T):                           # (3.16)
    R, p = T[:3, :3], T[:3, 3]
    return RpToTrans(R.T, -R.T @ p)

D = np.radians
T_sw = RpToTrans(Rz(D(90)), [0.90, -0.30, 0.75])
T_wp = RpToTrans(Rz(D(45)), [0.20, 0.15, 0.05])
T_pt = RpToTrans(Rx(D(180)), [0, 0, 0.03])
T_ft = RpToTrans(np.eye(3), [0, 0, 0.18])

T_st = T_sw @ T_wp @ T_pt                  # a) (3.17)
T_sf = T_st @ TransInv(T_ft)               # b) (3.18)
print(T_st.round(4), "\nflanets:", T_sf[:3, 3].round(4))
assert np.allclose(T_st[:3, 3], [0.75, -0.10, 0.83])
assert np.allclose(T_sf[:3, 3], [0.75, -0.10, 1.01])
assert np.allclose(TransInv(T_st), np.linalg.inv(T_st))

T_sw2 = RpToTrans(Rz(D(92)), [0.95, -0.28, 0.75])      # c) stol ko'chirildi
T_st2 = T_sw2 @ T_wp @ T_pt
yaw = np.degrees(np.arctan2(T_st2[1, 0], T_st2[0, 0]))
print("yangi TCP:", T_st2[:3, 3].round(4), " burchak:", round(yaw, 1))
assert np.isclose(yaw, 137.0)

# Nuqtaning bir jinsli koordinatalari: barmoq uchi asbob tizimida
r_t = np.array([0.0, 0.04, 0.0, 1.0])
print("barmoq uchi bazada:", (T_st @ r_t)[:3].round(4))
print("barcha sinovlar o'tdi")
