"""IV-VI boblar uchun umumiy funksiyalar: so(3)/se(3), matritsali eksponenta, PoE."""
import numpy as np

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def exp6(S, th):
    """e^{[S]th}: S = (w, v) vint o'qi, th - bo'g'im koordinatasi (3.23)."""
    w, v = np.asarray(S[:3], float), np.asarray(S[3:], float)
    T = np.eye(4)
    if np.allclose(w, 0):                       # ilgarilanma bo'g'im
        T[:3, 3] = v * th
        return T
    W = skew(w)
    R = np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * W @ W
    G = np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W
    T[:3, :3], T[:3, 3] = R, G @ v
    return T

def Ad(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6)); A[:3, :3] = R; A[3:, 3:] = R; A[3:, :3] = skew(p) @ R
    return A

def Tinv(T):
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4); Ti[:3, :3] = R.T; Ti[:3, 3] = -R.T @ p
    return Ti

def fk_space(M, Slist, th):
    """(4.13): T = e^{[S1]th1} ... e^{[Sn]thn} M"""
    T = np.eye(4)
    for S, t in zip(Slist, th):
        T = T @ exp6(S, t)
    return T @ M

def fk_body(M, Blist, th):
    """(4.16): T = M e^{[B1]th1} ... e^{[Bn]thn}"""
    T = M.copy()
    for B, t in zip(Blist, th):
        T = T @ exp6(B, t)
    return T

def screw_rev(w, q):
    """Aylanma bo'g'im: S = (w, -w x q)  (4.14)"""
    w = np.asarray(w, float); return np.r_[w, -np.cross(w, q)]

def screw_pri(v):
    """Ilgarilanma bo'g'im: S = (0, v)  (4.15)"""
    return np.r_[0, 0, 0, np.asarray(v, float)]

# ---------------- V va VI boblar uchun qo'shimchalar ----------------
def jacobian_space(Slist, th):
    """(5.10): J_si = [Ad_{e^[S1]th1 ... e^[S_{i-1}]th_{i-1}}] S_i"""
    Slist = [np.asarray(s, float) for s in Slist]
    J = np.zeros((6, len(Slist))); T = np.eye(4)
    for i, (S, t) in enumerate(zip(Slist, th)):
        J[:, i] = Ad(T) @ S
        T = T @ exp6(S, t)
    return J

def jacobian_body(Blist, th):
    """(5.14): J_bi = [Ad_{e^-[Bn]thn ... e^-[B_{i+1}]th_{i+1}}] B_i"""
    Blist = [np.asarray(b, float) for b in Blist]
    n = len(Blist); J = np.zeros((6, n)); T = np.eye(4)
    for i in range(n - 1, -1, -1):
        J[:, i] = Ad(T) @ Blist[i]
        T = T @ exp6(Blist[i], -th[i])
    return J

def log3(R):
    """SO(3) logarifmi: omega*theta vektori."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        k = np.argmax(np.diag(R))
        w = (R[:, k] + np.eye(3)[:, k]) / np.sqrt(2 * (1 + R[k, k]))
        return w * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th

def log6(T):
    """SE(3) logarifmi: V = (omega*theta, v*theta)."""
    R, p = T[:3, :3], T[:3, 3]; wt = log3(R); th = np.linalg.norm(wt)
    if th < 1e-9:
        return np.r_[0, 0, 0, p]
    w = wt / th; W = skew(w)
    Ginv = np.eye(3) / th - W / 2 + (1 / th - 1 / np.tan(th / 2) / 2) * W @ W
    return np.r_[wt, Ginv @ p * th]

def ik_body(Blist, M, Tsd, th0, ew=1e-3, ev=1e-4, kmax=30, log=None):
    """(6.21)-(6.23): Nyuton-Rafson usuli, jism Yakobiani bilan."""
    th = np.array(th0, float)
    for k in range(kmax + 1):
        Vb = log6(Tinv(fk_body(M, Blist, th)) @ Tsd)
        if log is not None:
            log.append((k, th.copy(), np.linalg.norm(Vb[:3]), np.linalg.norm(Vb[3:])))
        if np.linalg.norm(Vb[:3]) < ew and np.linalg.norm(Vb[3:]) < ev:
            return th, True
        th = th + np.linalg.pinv(jacobian_body(Blist, th)) @ Vb
    return th, False
