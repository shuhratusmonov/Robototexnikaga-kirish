"""X bob. Harakatni rejalashtirish: to'qnashuvni aniqlash, graf qidirish, to'rli usul,
RRT/RRT-Connect/PRM, potensial maydon, yo'lni silliqlash va optimallashtirish.
Barcha misollar tekis 2R manipulyator (L1 = 0,5 m, L2 = 0,4 m) va doiraviy to'siqlar uchun."""
import heapq
import numpy as np

L1, L2, RL = 0.5, 0.4, 0.03          # zvenolar uzunligi va kapsula radiusi, m
LIM = np.pi                           # bo'g'im chegaralari: -pi <= theta_i <= pi

# ---------------- geometriya va to'qnashuvni aniqlash (10.2) ----------------
def links(q):
    """Zvenolar uchlari: tayanch, tirsak, ishchi organ (to'g'ri kinematika, IV bob)."""
    q = np.atleast_2d(q)
    e = np.stack([L1 * np.cos(q[:, 0]), L1 * np.sin(q[:, 0])], 1)
    t = e + np.stack([L2 * np.cos(q[:, 0] + q[:, 1]), L2 * np.sin(q[:, 0] + q[:, 1])], 1)
    return np.zeros_like(e), e, t

def seg_point_dist(a, b, c):
    """(10.5): AB kesma va C nuqta orasidagi masofa (vektorlashgan)."""
    ab = b - a; ac = c - a
    u = np.clip(np.sum(ac * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0, 1)
    return np.linalg.norm(a + u[..., None] * ab - c, axis=-1)

def clearance(q, obs):
    """(10.6): robot (kapsulalar) va doiraviy to'siqlar orasidagi eng kichik masofa, m.
    Manfiy qiymat -- kesishish chuqurligi."""
    o, e, t = links(q); d = np.full(len(o), np.inf)
    for cx, cy, r in obs:
        c = np.array([cx, cy])
        d = np.minimum(d, np.minimum(seg_point_dist(o, e, c), seg_point_dist(e, t, c)) - r - RL)
    return d

def free(q, obs):
    """(10.3): q erkin konfiguratsiyami (to'qnashuv yo'q va bo'g'im chegaralari ichida)."""
    q = np.atleast_2d(q)
    return (clearance(q, obs) > 0) & np.all(np.abs(q) <= LIM, 1)

def edge_free(qa, qb, obs, res=0.02):
    """(10.7): qa--qb kesmasini res (rad) qadam bilan tekshirish."""
    n = max(2, int(np.ceil(np.linalg.norm(qb - qa) / res)) + 1)
    s = np.linspace(0, 1, n)[:, None]
    return bool(np.all(free(qa + s * (qb - qa), obs)))

def lipschitz_margin(h):
    """(10.7): bo'g'imlar |dtheta_i| <= h/2 ga o'zgarganda robot nuqtalarining eng katta siljishi."""
    return ((L1 + L2) + L2) * h / 2

def cspace_grid(obs, n=181, safe=True):
    """C-fazoni n x n to'r bilan diskretlash; True -- to'siq (C_obs).
    safe=True: tugunda masofa (10.7) zaxiradan katta bo'lishi talab qilinadi --
    shunda qo'shni tugunlarni tutashtiruvchi qirralar ham albatta erkin bo'ladi."""
    th = np.linspace(-LIM, LIM, n); T1, T2 = np.meshgrid(th, th, indexing='ij')
    Q = np.stack([T1.ravel(), T2.ravel()], 1)
    m = lipschitz_margin(th[1] - th[0]) if safe else 0.0
    occ = ~((clearance(Q, obs) > m) & np.all(np.abs(Q) <= LIM, 1)).reshape(n, n)
    return th, occ

# ---------------- graf qidirish (10.3) ----------------
def astar(occ, s, g, w=1.0, conn=8):
    """(10.8)-(10.10): to'rda A* (w = 0 -- Deykstra). s, g -- (i, j) indekslar.
    Qaytaradi: yo'l (indekslar ro'yxati), ochilgan tugunlar soni, narx."""
    n1, n2 = occ.shape
    mv = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if conn == 8: mv += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    h = lambda p: w * np.hypot(p[0] - g[0], p[1] - g[1])
    gc = {s: 0.0}; par = {s: None}; pq = [(h(s), 0.0, s)]; closed = set()
    while pq:
        f, c, p = heapq.heappop(pq)
        if p in closed: continue
        closed.add(p)
        if p == g:
            path = [p]
            while par[path[-1]] is not None: path.append(par[path[-1]])
            return path[::-1], len(closed), c
        for di, dj in mv:
            r = (p[0] + di, p[1] + dj)
            if not (0 <= r[0] < n1 and 0 <= r[1] < n2) or occ[r]: continue
            nc = c + np.hypot(di, dj)
            if nc < gc.get(r, np.inf):
                gc[r] = nc; par[r] = p; heapq.heappush(pq, (nc + h(r), nc, r))
    return None, len(closed), np.inf

def graph_dijkstra(V, E, s, g):
    """Ixtiyoriy graf (tugunlar V, qo'shnilar ro'yxati E[i] = [(j, w)]) uchun Deykstra."""
    d = np.full(len(V), np.inf); d[s] = 0; par = [-1] * len(V); pq = [(0.0, s)]
    while pq:
        c, i = heapq.heappop(pq)
        if c > d[i]: continue
        if i == g: break
        for j, w_ in E[i]:
            if c + w_ < d[j]: d[j] = c + w_; par[j] = i; heapq.heappush(pq, (d[j], j))
    if not np.isfinite(d[g]): return None, np.inf
    path = [g]
    while path[-1] != s: path.append(par[path[-1]])
    return [V[i] for i in path[::-1]], d[g]

# ---------------- tanlamaga asoslangan rejalashtirgichlar (10.5) ----------------
def sample(rng):
    return rng.uniform(-LIM, LIM, 2)

def steer(a, b, step):
    d = b - a; L = np.linalg.norm(d)
    return b.copy() if L <= step else a + d * step / L

def rrt(q0, q1, obs, rng, step=0.2, bias=0.05, iters=5000):
    """(10.12): RRT. Qaytaradi: yo'l (yoki None), tugunlar, ota-tugunlar, iteratsiyalar."""
    V = [q0.copy()]; P = [-1]
    for k in range(iters):
        qr = q1 if rng.random() < bias else sample(rng)
        A = np.array(V); i = int(np.argmin(np.sum((A - qr)**2, 1)))
        qn = steer(V[i], qr, step)
        if not edge_free(V[i], qn, obs): continue
        V.append(qn); P.append(i)
        if np.linalg.norm(qn - q1) <= step and edge_free(qn, q1, obs):
            V.append(q1.copy()); P.append(len(V) - 2)
            path = [len(V) - 1]
            while P[path[-1]] != -1: path.append(P[path[-1]])
            return [V[j] for j in path[::-1]], V, P, k + 1
    return None, V, P, iters

def rrt_connect(q0, q1, obs, rng, step=0.2, iters=5000):
    """RRT-Connect -- ikki daraxt bir-biriga qarab o'stiriladi."""
    Ta, Tb = ([q0.copy()], [-1]), ([q1.copy()], [-1]); swap = False
    def nearest(T, q): return int(np.argmin(np.sum((np.array(T[0]) - q)**2, 1)))
    def extend(T, q):
        i = nearest(T, q); qn = steer(T[0][i], q, step)
        if not edge_free(T[0][i], qn, obs): return None
        T[0].append(qn); T[1].append(i); return len(T[0]) - 1
    def branch(T, j):
        out = [j]
        while T[1][out[-1]] != -1: out.append(T[1][out[-1]])
        return [T[0][x] for x in out]
    for k in range(iters):
        ja = extend(Ta, sample(rng))
        if ja is not None:
            qt = Ta[0][ja]
            while True:                                   # «connect»: qadamlab yetib borish
                jb = extend(Tb, qt)
                if jb is None: break
                if np.linalg.norm(Tb[0][jb] - qt) < 1e-9:
                    pa, pb = branch(Ta, ja)[::-1], branch(Tb, jb)[1:]
                    path = pa + pb
                    return (path[::-1] if swap else path), len(Ta[0]) + len(Tb[0]), k + 1
        Ta, Tb = Tb, Ta; swap = not swap
    return None, len(Ta[0]) + len(Tb[0]), iters

def prm(obs, rng, n=300, k=10):
    """PRM -- yo'l xaritasini qurish (bir marta). Qaytaradi tugunlar va qo'shnilar."""
    V = []
    while len(V) < n:
        q = sample(rng)
        if free(q, obs)[0]: V.append(q)
    A = np.array(V); E = [[] for _ in V]
    for i, q in enumerate(V):
        d = np.linalg.norm(A - q, axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if any(x == j for x, _ in E[i]): continue
            if edge_free(q, V[j], obs):
                E[i].append((int(j), d[j])); E[j].append((i, d[j]))
    return V, E

def prm_query(V, E, q0, q1, obs, k=10):
    """Xaritaga q0, q1 ni ulab, Deykstra bilan yo'l topish (ko'p so'rovli rejalashtirish)."""
    V = V + [q0, q1]; E = [list(e) for e in E] + [[], []]; A = np.array(V)
    for i in (len(V) - 2, len(V) - 1):
        d = np.linalg.norm(A - V[i], axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if edge_free(V[i], V[j], obs):
                E[i].append((int(j), d[j])); E[j].append((i, d[j]))
    return graph_dijkstra(V, E, len(V) - 2, len(V) - 1)

# ---------------- yo'l sifati, silliqlash va optimallashtirish (10.6) ----------------
def path_length(path):
    P = np.array(path); return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))

def shortcut(path, obs, rng, iters=200):
    """(10.20): tasodifiy qisqartirish -- ikki nuqta to'g'ri ko'rinsa, oradagilarni olib tashlash."""
    P = [np.array(p) for p in path]
    for _ in range(iters):
        if len(P) < 3: break
        i, j = sorted(rng.choice(len(P), 2, replace=False))
        if j - i < 2: continue
        if edge_free(P[i], P[j], obs): P = P[:i + 1] + P[j:]
    return P

def resample(path, ds=0.05):
    P = np.array(path); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], max(3, int(L[-1] / ds) + 1))
    return np.stack([np.interp(s, L, P[:, i]) for i in range(P.shape[1])], 1)

def optimize_path(path, obs, w=0.5, d0=0.10, iters=300, alpha=0.1):
    """(10.18)-(10.19): yo'lni gradient bo'yicha optimallashtirish (CHOMP g'oyasi):
    J = sum |q_{i+1} - q_i|^2 + w * sum c(q_i),  c = (d0 - d)^2 / (2 d0), agar d < d0."""
    Q = resample(path).copy(); h = 1e-4
    def cost(q):
        d = clearance(q, obs); return np.where(d < d0, (d0 - d)**2 / (2 * d0), 0.0)
    for _ in range(iters):
        g = np.zeros_like(Q)
        g[1:-1] = 2 * (2 * Q[1:-1] - Q[:-2] - Q[2:])              # silliqlik hadi gradienti
        for k in range(2):                                        # to'siq hadi: sonli gradient
            e = np.zeros(2); e[k] = h
            g[1:-1, k] += w * (cost(Q[1:-1] + e) - cost(Q[1:-1] - e)) / (2 * h)
        Q[1:-1] -= alpha * g[1:-1]
    return Q

# ---------------- sun'iy potensial maydon (10.6) ----------------
def potential_step(x, goal, circles, zeta=1.0, eta=0.02, rho0=0.25, step=0.01):
    """(10.15)-(10.17): nuqta robot uchun tortuvchi + itaruvchi maydon gradienti bo'yicha qadam."""
    F = -zeta * (x - goal)
    for cx, cy, r in circles:
        dv = x - np.array([cx, cy]); dist = np.linalg.norm(dv); rho = dist - r
        if 0 < rho < rho0:
            F += eta * (1 / rho - 1 / rho0) / rho**2 * dv / dist
    n = np.linalg.norm(F)
    return x + step * F / max(n, 1e-12) * min(1.0, n), n

def potential_path(x0, goal, circles, n=3000, **kw):
    X = [np.array(x0, float)]
    for _ in range(n):
        x, Fn = potential_step(X[-1], goal, circles, **kw); X.append(x)
        if np.linalg.norm(x - goal) < 0.01 or Fn < 1e-3: break
    return np.array(X)

# ---------------- misol sahnasi ----------------
OBS = [(0.62, 0.25, 0.12), (0.05, 0.70, 0.10), (-0.60, 0.35, 0.08), (0.35, -0.62, 0.10)]
Q0 = np.radians([-30.0, 40.0]); Q1 = np.radians([120.0, -30.0])

if __name__ == '__main__':
    assert free(Q0, OBS)[0] and free(Q1, OBS)[0]
    th, occ = cspace_grid(OBS, 91)
    print("C_obs ulushi:", round(occ.mean(), 3))
    print("barcha sinovlar o'tdi")
