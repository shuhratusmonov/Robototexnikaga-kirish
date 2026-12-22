"""Robototexnikaga kirish darsligi, 3.2-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def is_SO3(R, tol=1e-9):
    return np.allclose(R.T @ R, np.eye(3), atol=tol) and np.isclose(np.linalg.det(R), 1)

def project_SO3(M):
    """Eng yaqin aylanish matritsasi (SVD)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R

D = np.radians
R_st = Rz(D(30)) @ Rx(D(180))                 # a)
p_s = R_st @ np.array([0, 0, 0.15])          # b)
z_fix = (Rx(D(10)) @ R_st)[:, 2]              # c) qo'zg'almas o'q atrofida
z_body = (R_st @ Rx(D(10)))[:, 2]             # c) jism o'qi atrofida
print(R_st.round(4), p_s.round(4), z_fix.round(3), z_body.round(3), sep="\n")
assert is_SO3(R_st) and np.allclose(p_s, [0, 0, -0.15])
assert np.isclose(np.degrees(np.arccos(-z_fix[2])), 10)
assert np.isclose(np.degrees(np.arccos(-z_body[2])), 10)

# 10 000 ta kichik aylanish: xatolar yig'iladi, so'ng proyeksiya
R = np.eye(3)
dR = (Rz(1e-3) @ Rx(2e-3)).astype(np.float32)
for _ in range(10000):
    R = (R @ dR).astype(np.float32)
err = np.abs(R.T @ R - np.eye(3)).max()
R_fix = project_SO3(R.astype(float))
print(f"ortogonallik xatosi: {err:.1e} -> {np.abs(R_fix.T @ R_fix - np.eye(3)).max():.1e}")
assert is_SO3(R_fix)
print("barcha sinovlar o'tdi")
