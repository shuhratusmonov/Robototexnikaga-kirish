"""XII bob. Ushlash va manipulyatsiya: kontakt kinematikasi, kontakt kuch vintlari, shakl va kuch
bo'yicha qamrash (form/force closure), ishqalanish konuslari, ushlash sifati, ushlash kuchi,
ag'darilish va sirpanish, itarish."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

# ---------------- kontakt kinematikasi (12.1)-(12.3) ----------------
def point_vel(V, p):
    """Tekis tezlik vinti V = (w, vx, vy) bilan harakatlanayotgan jismdagi p nuqtaning tezligi."""
    w, vx, vy = V
    return np.array([vx - w * p[1], vy + w * p[0]])

def contact_mode(VA, VB, p, n, tol=1e-9):
    """(12.2)-(12.3): A jismning B ga nisbatan kontakt holati. n -- B dan A ga yo'nalgan normal.
    'B' -- ajralish, 'R' -- dumalash (yopishish), 'S' -- sirpanish, 'X' -- kirib ketish (taqiqlangan)."""
    dv = point_vel(VA, p) - point_vel(VB, p); vn = n @ dv
    if vn < -tol: return 'X'
    if vn > tol: return 'B'
    return 'R' if np.linalg.norm(dv) < tol else 'S'

# ---------------- kontakt kuch vintlari va shakl bo'yicha qamrash (12.4)-(12.7) ----------------
def wrench(p, n):
    """(12.4): tekis kontakt kuch vinti F = (m_z, f_x, f_y), m_z = p x n."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return np.array([p[0] * n[1] - p[1] * n[0], n[0], n[1]])

def closure(F):
    """(12.5)-(12.6): ustunlari F bo'lgan kuch vintlari butun fazoni musbat qamraydimi.
    Shart: rank F = n va F k = 0, k_i >= 1 tizimi yechimga ega (chiziqli dasturlash)."""
    F = np.asarray(F, float); n, j = F.shape
    if np.linalg.matrix_rank(F) < n: return False, None
    r = linprog(np.ones(j), A_eq=F, b_eq=np.zeros(n), bounds=[(1, None)] * j, method='highs')
    return r.status == 0, (r.x if r.status == 0 else None)

def form_closure(contacts):
    """Ishqalanishsiz kontaktlar [(p, n), ...] bo'yicha shakl bo'yicha qamrash."""
    return closure(np.array([wrench(p, n) for p, n in contacts]).T)

# ---------------- ishqalanish konuslari va kuch bo'yicha qamrash (12.8)-(12.10) ----------------
def cone_edges(n, mu):
    """(12.9): tekis ishqalanish konusining ikki chekka yo'nalishi (n ni +-arctan mu ga burish)."""
    a = np.arctan(mu); n = np.asarray(n, float) / np.linalg.norm(n)
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return R(a) @ n, R(-a) @ n

def friction_wrenches(contacts, mu):
    return np.array([wrench(p, e) for p, n in contacts for e in cone_edges(n, mu)]).T

def force_closure(contacts, mu):
    """(12.10): ishqalanishli kontaktlar bo'yicha kuch bo'yicha qamrash."""
    return closure(friction_wrenches(contacts, mu))

def antipodal_ok(p1, n1, p2, n2, mu):
    """Ikki barmoqli tekis ushlash: p1-p2 chizig'i ikkala ishqalanish konusi ichida (Nguyen sharti)."""
    d = np.asarray(p2, float) - p1; d /= np.linalg.norm(d); a = np.arctan(mu)
    ang = lambda u, v: np.arccos(np.clip(u @ v / np.linalg.norm(v), -1, 1))
    return ang(d, np.asarray(n1, float)) < a - 1e-12 and ang(-d, np.asarray(n2, float)) < a - 1e-12

# ---------------- ushlash sifati (12.11) ----------------
def epsilon_quality(contacts, mu, L=1.0):
    """(12.11): Ferrari--Kanni epsilon ko'rsatkichi: birlik chekka kuchli kontakt kuch vintlari
    qavariq qobig'i ichiga sig'adigan, markazi koordinata boshida bo'lgan eng katta shar radiusi.
    Moment L ga bo'linadi (o'lchovsizlash). Qamrash bo'lmasa 0."""
    W = friction_wrenches(contacts, mu) * np.c_[[1 / L, 1, 1]]
    W = np.c_[W, np.zeros(3)].T
    try:
        h = ConvexHull(W)
    except Exception:
        return 0.0
    d = -h.equations[:, -1]
    return float(max(0.0, d.min()))

# ---------------- ushlash kuchi va statika (12.12)-(12.16) ----------------
G = 9.81
def grip_force(m, a, mu, nf=2, S=2.0):
    """(12.12): parallel ushlagich (nf ta ishqalanish yuzasi) bilan vertikal tezlanish a da
    jismni ushlab turish uchun kerakli siqish kuchi N = m (g + a) S / (nf mu)."""
    return m * (G + a) * S / (nf * mu)

def vacuum_force(dp_kPa, d_mm, n=1):
    """(12.13): vakuum so'rg'ichining nazariy ko'tarish kuchi F = dp * A (N)."""
    return n * dp_kPa * 1e3 * np.pi * (d_mm / 1000)**2 / 4

def tip_or_slide(F_h, mu, m, w):
    """(12.15): balandligi h da gorizontal itarilgan quti (asos kengligi w) avval
    sirpanadimi yoki ag'dariladimi. F_h = h (itarish balandligi). Qaytaradi: rejim, chegaraviy kuchlar."""
    F_slide = mu * m * G; F_tip = m * G * w / (2 * F_h)
    return ('sirpanish' if F_slide < F_tip else "ag'darilish"), F_slide, F_tip

def equilibrium(contacts, mu, w_ext):
    """(12.14): ishqalanish konuslaridagi kontakt kuchlari tashqi kuch vinti w_ext ni muvozanatlay oladimi:
    E k = -w_ext, k >= 0 (E -- konus chekka kuch vintlari). Qaytaradi: (mumkin, k)."""
    E = friction_wrenches(contacts, mu)
    r = linprog(np.ones(E.shape[1]), A_eq=E, b_eq=-np.asarray(w_ext, float), bounds=[(0, None)] * E.shape[1], method='highs')
    return r.status == 0, (r.x if r.status == 0 else None)

def max_push(contacts, mu, m, p_push, d_push, Fmax=1e4):
    """Og'irlik m g va p_push nuqtada d_push yo'nalishidagi itarish kuchi F ostida muvozanat saqlanadigan
    eng katta F (bisektsiya)."""
    def tot(F):
        f = F * np.asarray(d_push, float) / np.linalg.norm(d_push)
        mz = p_push[0] * f[1] - p_push[1] * f[0]
        return np.array([mz, f[0], f[1] - m * G])   # og'irlik markazi koordinata boshida deb olinadi
    lo, hi = 0.0, Fmax
    for _ in range(60):
        mid = (lo + hi) / 2
        if equilibrium(contacts, mu, tot(mid))[0]: lo = mid
        else: hi = mid
    return lo

def push_sticks(push_dir, n, mu):
    """(12.16): itaruvchi va jism orasidagi kontakt yopishadimi: itarish yo'nalishi konus ichida."""
    d = np.asarray(push_dir, float); d /= np.linalg.norm(d); n = np.asarray(n, float); n /= np.linalg.norm(n)
    return np.arccos(np.clip(d @ n, -1, 1)) <= np.arctan(mu) + 1e-12

if __name__ == '__main__':
    sq = 0.05   # yarim tomoni 0,05 m bo'lgan kvadrat
    four = [((sq, 0.02), (-1, 0)), ((-sq, -0.02), (1, 0)), ((0.02, sq), (0, -1)), ((-0.02, -sq), (0, 1))]
    assert form_closure(four)[0] and not form_closure(four[:3])[0]
    assert not form_closure([((sq, 0), (-1, 0)), ((-sq, 0), (1, 0)), ((0, sq), (0, -1)), ((0, -sq), (0, 1))])[0]
    assert force_closure([((sq, 0), (-1, 0)), ((-sq, 0), (1, 0))], 0.3)[0]
    assert abs(grip_force(2, 5, 0.3) - 98.7) < 0.1
    print("barcha sinovlar o'tdi")
