"""Procedural skybox: inside Rama (Arthur C. Clarke), standing on the northern plain.

Luanti coordinates (left-handed): +X east, +Y up, +Z north.
Rama's spin axis runs along Z: north = hub with the three stairways,
south = Big Horn. Cylindrical Sea in the middle, New York on its island.

Face order (Luanti set_sky): Y+, Y-, X+, X-, Z-, Z+.
Top/bottom are oriented toward the east face, as the Luanti API docs say.
"""
import numpy as np
from PIL import Image
import sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
SS = 2                      # supersampling factor
os.makedirs(OUT, exist_ok=True)

R = 8000.0                  # Rama radius (m)
ZN, ZS = 25000.0, -25000.0  # rims of the end caps
DN, DS = 3500.0, 3500.0     # depth of the end bowls
SEA_N, SEA_S = 5000.0, -5000.0
H = 3.0                     # eye height
EYE = np.array([0.0, -R + H, 12000.0])
PIX_ANG = (np.pi / 2) / SIZE

LAND_CENTERS = np.radians([-90.0, 30.0, 150.0])
TROUGH_CENTERS = np.radians([90.0, -150.0, -30.0])
TROUGH_HALF = np.radians(14.0)

HAZE = np.array([0.70, 0.75, 0.82])
HAZE_DIST = 60000.0


def h2(ix, iy, seed=0):
    x = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
         + seed * 1442695041) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return x.astype(np.float64) / 4294967296.0


def vnoise(x, y, seed=0):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    ix = ix.astype(np.int64); iy = iy.astype(np.int64)
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    a = h2(ix, iy, seed); b = h2(ix + 1, iy, seed)
    c = h2(ix, iy + 1, seed); d = h2(ix + 1, iy + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(x, y, oct=4, seed=0):
    s, amp, tot = 0.0, 0.5, 0.0
    for i in range(oct):
        s = s + amp * vnoise(x, y, seed + i * 17)
        tot += amp; x = x * 2.03; y = y * 2.03; amp *= 0.5
    return s / tot


def angdiff(a, b):
    return np.angle(np.exp(1j * (a - b)))


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


LAND_PAL = np.array([
    [0.50, 0.44, 0.33], [0.36, 0.40, 0.30], [0.58, 0.50, 0.38],
    [0.30, 0.33, 0.31], [0.48, 0.38, 0.28], [0.40, 0.44, 0.40],
    [0.62, 0.57, 0.46], [0.30, 0.28, 0.24], [0.44, 0.47, 0.36],
    [0.55, 0.42, 0.32]])
LAND_MEAN = LAND_PAL.mean(0)

# cities: (phi deg, z m, half-size along arc m, half-size along z m)
CITIES = [(-75, 17000, 1400, 1600), (-110, 8500, 1000, 1200),
          (25, 15000, 1500, 1300), (45, 9000, 900, 1700),
          (160, 18500, 1300, 1100), (135, 11000, 1100, 1400),
          (-95, -13000, 1500, 1500), (35, -16000, 1300, 1600),
          (150, -11000, 1200, 1300), (-80, 21500, 800, 900)]


def city_pattern(u, v, w, seed):
    """u,v local metres; returns colour and mask-darkness."""
    blk = 45.0
    iu, iv = np.floor(u / blk), np.floor(v / blk)
    fu, fv = u / blk - iu, v / blk - iv
    street = (fu < 0.2) | (fv < 0.2)
    hgt = h2(iu.astype(np.int64), iv.astype(np.int64), seed)
    roof = 0.55 + 0.45 * hgt
    shade = np.where((fu > 0.72) | (fv > 0.78), 0.55, 1.0)
    c = roof * shade
    c = np.where(street, 0.16, c)
    c = c * w + 0.56 * (1 - w)
    # broad avenues and districts stay visible from far away
    avenue = ((u % 400) < 18) | ((v % 400) < 18)
    c = np.where(avenue, 0.22, c)
    dist_t = 0.85 + 0.3 * h2(np.floor(u / 400).astype(np.int64), np.floor(v / 400).astype(np.int64), seed + 7)
    c = c * dist_t
    return np.stack([c * 0.97, c * 0.99, c * 1.03], -1)


def shade_cylinder(p, dist, cosi):
    phi = np.arctan2(p[:, 1], p[:, 0])
    z = p[:, 2]
    s = phi * R                                   # arc metres
    foot = dist * PIX_ANG / np.maximum(cosi, 0.05)  # pixel footprint (m)
    n = len(z)
    col = np.zeros((n, 3))

    # --- land: field patchwork -----------------------------------------
    cw, ch = 420.0, 650.0
    jit = fbm(s / 3000, z / 3000, 2, 5) * 300
    i1 = np.floor((s + jit) / cw); i2 = np.floor((z - jit) / ch)
    r1 = h2(i1.astype(np.int64), i2.astype(np.int64), 1)
    # sub-divide some fields
    sub = h2(i1.astype(np.int64), i2.astype(np.int64), 2) > 0.5
    j1 = np.floor((s + jit) / (cw / 3)); j2 = np.floor((z - jit) / (ch / 2))
    r2 = h2(j1.astype(np.int64), j2.astype(np.int64), 3)
    r = np.where(sub, r2, r1)
    base = LAND_PAL[(r * len(LAND_PAL)).astype(int) % len(LAND_PAL)]
    # furrow stripes inside fields
    stripe = 0.5 + 0.5 * np.sin((np.where(r1 > 0.5, s, z)) / 9.0)
    wf = np.clip(1 - foot / 25.0, 0, 1)[:, None]
    base = base * (1 - 0.08 * stripe[:, None] * wf)
    # channels between fields
    fu = ((s + jit) / cw) % 1; fz = ((z - jit) / ch) % 1
    line = np.minimum(np.minimum(fu, 1 - fu) * cw, np.minimum(fz, 1 - fz) * ch)
    lw = np.clip(1 - foot / 60.0, 0, 1)
    chan = (line < 6) * lw
    base = base * (1 - 0.45 * chan[:, None])
    wd = np.clip(1 - foot / (cw * 0.6), 0, 1)[:, None]
    land = base * wd + LAND_MEAN * (1 - wd)
    land = land * 0.8 + LAND_MEAN * 0.2
    # large-scale tonal variation + fine grit (visible near the eye)
    big = fbm(s / 6000, z / 6000, 3, 9)
    land = land * (0.85 + 0.3 * big)[:, None]
    grit_w = np.clip(1 - foot / 0.5, 0, 1)[:, None]
    grit = fbm(s / 0.35, z / 0.35, 4, 11)
    land = land * (1 - grit_w * 0.25 * (grit[:, None] - 0.5) * 2)

    # cities
    for k, (pd, zc, hs, hz) in enumerate(CITIES):
        du = angdiff(phi, np.radians(pd)) * R
        dv = z - zc
        edge = np.maximum(np.abs(du) / hs, np.abs(dv) / hz)
        m = edge < 1
        if m.any():
            cw_ = np.clip(1 - foot[m] / 40.0, 0, 1)
            cc = city_pattern(du[m] + 1e4, dv[m] + 1e4, cw_, 40 + k)
            # wall around city
            wall = (edge[m] > 0.97)
            cc[wall] = 0.75
            land[m] = cc
    col[:] = land

    # --- Cylindrical Sea -------------------------------------------------
    sea = (z > SEA_S) & (z < SEA_N)
    if sea.any():
        ws = np.clip(1 - foot[sea] / 30, 0, 1)
        wave = fbm(s[sea] / 90, z[sea] / 40, 3, 21)
        big = fbm(s[sea] / 4000, z[sea] / 2500, 3, 22)
        w = np.array([0.06, 0.20, 0.24]) * (0.7 + 0.6 * big)[:, None]
        streak = fbm(s[sea] / 1500, z[sea] / 300, 3, 23)
        w = w * (0.85 + 0.3 * streak)[:, None]
        w = w * (1 + 0.35 * (wave[:, None] - 0.5) * ws[:, None])
        # reflections of the light troughs on the far shore side
        dref = np.full(sea.sum(), 9.0)
        for tc in TROUGH_CENTERS:
            dref = np.minimum(dref, np.abs(angdiff(phi[sea], tc)))
        refl = np.exp(-(dref / (TROUGH_HALF * 1.6)) ** 2) * (0.6 + 0.4 * wave)
        w = w + 0.25 * refl[:, None] * np.array([0.75, 0.85, 0.9])
        w = w + 0.08 * (1 - cosi[sea])[:, None] * np.array([0.6, 0.75, 0.85])
        col[sea] = w
        # New York island, centred in the sea
        du = angdiff(phi[sea], np.radians(150)) * R
        dv = z[sea] - 0.0
        e = (du / 4500) ** 2 + (dv / 1300) ** 2
        isl = e < 1
        if isl.any():
            cw_ = np.clip(1 - foot[sea][isl] / 30.0, 0, 1)
            cc = city_pattern(du[isl] + 1e4, dv[isl] + 1e4, cw_, 99)
            cc = cc * 1.2
            beach = e[isl] > 0.9
            cc[beach] = [0.62, 0.60, 0.55]
            tmp = col[sea]; tmp[isl] = cc; col[sea] = tmp
    # northern shore: low bright embankment ; southern shore: 500 m cliff
    ns = np.abs(z - SEA_N) < 60
    col[ns] = [0.70, 0.70, 0.68]
    cliff = (z <= SEA_S) & (z > SEA_S - 700)
    if cliff.any():
        striation = 0.85 + 0.15 * np.sin(s[cliff] / 35.0) * np.clip(1 - foot[cliff] / 20, 0, 1)
        t = (SEA_S - z[cliff]) / 700
        cc = np.array([0.78, 0.77, 0.74]) * (striation * (0.85 + 0.15 * t))[:, None]
        col[cliff] = cc

    # --- light troughs (the six "suns") ---------------------------------
    dmin = np.full(n, 9.0)
    for tc in TROUGH_CENTERS:
        dmin = np.minimum(dmin, np.abs(angdiff(phi, tc)))
    tr = dmin < TROUGH_HALF
    if tr.any():
        x = dmin[tr] / TROUGH_HALF            # 0 centre .. 1 edge
        # metallic gutter walls, then blinding core
        wall = np.array([0.30, 0.31, 0.33]) * (0.8 + 0.3 * x)[:, None]
        core = smooth(0.62, 0.48, x)
        ribs = 0.9 + 0.1 * np.sin(z[tr] / 150.0) * np.clip(1 - foot[tr] / 60, 0, 1)
        lightc = np.array([1.0, 0.98, 0.93]) * (1.35 * ribs)[:, None]
        cc = wall * (1 - core[:, None]) + lightc * core[:, None]
        # the troughs stop short of the sea (on both shores)
        cut = (z[tr] > SEA_S - 300) & (z[tr] < SEA_N + 300)
        cc[cut] = col[tr][cut]
        col[tr] = cc
    # gentle illumination falloff: land near troughs is brighter
    glow = np.exp(-(np.maximum(dmin - TROUGH_HALF, 0)) / 0.25)
    glow = np.where((z > SEA_S - 300) & (z < SEA_N + 300), glow * 0.4, glow)
    col = col * (0.88 + 0.30 * glow)[:, None] * np.where(tr, 1.0, 1.0)[:, None]
    return col


def shade_cap(p, dist, north):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    rho = np.hypot(x, y)
    ang = np.arctan2(y, x)
    rn = rho / R
    foot = dist * PIX_ANG / 0.6
    col = np.zeros((len(z), 3))
    base = np.array([0.50, 0.52, 0.56]) if north else np.array([0.44, 0.45, 0.48])
    # concentric terraces
    tw = 1.0 / 7
    ring = (rn / tw) % 1
    ridx = np.floor(rn / tw)
    tone = 0.80 + 0.25 * h2(ridx.astype(np.int64), np.zeros_like(ridx, dtype=np.int64), 70 + north)
    edgew = np.clip(1 - foot / 40, 0, 1)
    terr = np.where(ring > 0.93, 0.6, 1.0) * edgew + (1 - edgew) * 0.97
    c = base[None, :] * (tone * terr)[:, None]
    # radial panelling
    pan = 0.95 + 0.05 * np.sign(np.sin(ang * 36))
    c = c * pan[:, None]
    # troughs continue onto the caps as dark radial grooves with faint light
    for tc in TROUGH_CENTERS:
        da = np.abs(angdiff(ang, tc)) * rho
        g = da < (TROUGH_HALF * R * (0.25 + 0.75 * rn))
        c[g] = c[g] * 0.55 + np.array([0.25, 0.25, 0.24])
    if north:
        # three stairways (Alpha, Beta, Gamma) down the land strips
        for lc in LAND_CENTERS:
            da = np.abs(angdiff(ang, lc)) * rho
            width = 60 + 260 * rn
            st = (da < width) & (rn > 0.07)
            if st.any():
                step = np.sin(rho[st] / 6.0) * np.clip(1 - foot[st] / 8, 0, 1)
                c[st] = np.array([0.80, 0.80, 0.80]) * (0.9 + 0.1 * step)[:, None]
                rail = (np.abs(da[st] - width[st]) < 25)
                c[st][rail] = 0.95
            # ladders near the hub
            lad = (da < 25) & (rn <= 0.07) & (rn > 0.035)
            c[lad] = 0.85
        hub = rn < 0.035
        c[hub] = np.array([0.20, 0.21, 0.24]) * (0.6 + 0.4 * (rn[hub] / 0.035))[:, None]
        airlock = (rn < 0.012)
        c[airlock] = [0.55, 0.55, 0.58]
    else:
        c = c * 0.9
    return c


def cyl_hit(o, d):
    # inside cylinder radius R around Z axis
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (o[0] * d[:, 0] + o[1] * d[:, 1])
    c = o[0] ** 2 + o[1] ** 2 - R * R
    disc = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (-b + disc) / (2 * a)
    t[a < 1e-12] = np.inf
    return t


def bowl_hit(o, d, zr, depth, sign):
    # surface z = zr + sign*depth*(1 - rho^2/R^2)
    k = sign * depth / (R * R)
    A = k * (d[:, 0] ** 2 + d[:, 1] ** 2)
    B = d[:, 2] + k * 2 * (o[0] * d[:, 0] + o[1] * d[:, 1])
    C = o[2] - zr - sign * depth + k * (o[0] ** 2 + o[1] ** 2)
    disc = B * B - 4 * A * C
    sq = np.sqrt(np.maximum(disc, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (-B - sq) / (2 * A); t2 = (-B + sq) / (2 * A)
        tl = -C / B
    t1 = np.where(np.abs(A) < 1e-14, tl, t1)
    t2 = np.where(np.abs(A) < 1e-14, tl, t2)
    tt = np.stack([t1, t2], 1)
    tt[(tt <= 1e-3) | ~np.isfinite(tt)] = np.inf
    tt[disc < 0] = np.inf
    # keep only hits inside the radius
    for j in range(2):
        pz = o[None, :] + d * tt[:, j:j + 1]
        bad = np.hypot(pz[:, 0], pz[:, 1]) > R * 1.0005
        tt[bad, j] = np.inf
    return tt.min(1)


# --- horns (south end) -------------------------------------------------
ZSC = ZS - DS                                  # south bowl centre depth
HORNS = [(0.0, 0.0, ZSC, ZSC + 9000.0, 1700.0)]  # (cx, cy, zbase, zapex, rbase)
for k in range(6):
    a = np.radians(k * 60 + 0)
    rr = 3800.0
    zb = ZS - DS * (1 - (rr / R) ** 2)
    HORNS.append((rr * np.cos(a), rr * np.sin(a), zb - 200, zb + 3300.0, 420.0))


def horn_sdf(p):
    best = np.full(len(p), np.inf); idx = np.zeros(len(p), int)
    for i, (cx, cy, zb, za, rb) in enumerate(HORNS):
        q = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
        w = p[:, 2]
        hh = za - zb
        L = np.hypot(hh, rb)
        d = (q * hh - (za - w) * rb) / L
        d = np.where(w > za, np.hypot(q, w - za), d)
        d = np.maximum(d, zb - w)
        m = d < best
        best = np.where(m, d, best); idx = np.where(m, i, idx)
    # flying buttresses: thin rings linking the small horns to the big one
    for k in range(6):
        a = np.radians(k * 60 + 30)
        # segment from big horn surface toward midpoint between small horns
        za = ZS - 600.0
        p0 = np.array([0.0, 0.0, za + 1500])
        p1 = np.array([3300 * np.cos(a), 3300 * np.sin(a), za])
        ba = p1 - p0
        pa = p - p0
        hcl = np.clip((pa @ ba) / (ba @ ba), 0, 1)
        d = np.linalg.norm(pa - hcl[:, None] * ba, axis=1) - 90
        m = d < best
        best = np.where(m, d, best); idx = np.where(m, 100 + k, idx)
    return best, idx


def trace_horns(o, d, tmax):
    n = len(d)
    t = np.full(n, np.inf)
    # start where ray passes z = ZS + 2500 (above highest horn tip ~ -16500 ok)
    zstart = ZSC + 9100.0
    with np.errstate(divide='ignore'):
        t0 = (zstart - o[2]) / d[:, 2]
    act = (d[:, 2] < 0) & (t0 < tmax)
    if not act.any():
        return t, np.zeros(n, int)
    ii = np.where(act)[0]
    tc = np.maximum(t0[ii], 0)
    hitidx = np.zeros(n, int)
    alive = np.ones(len(ii), bool)
    for it in range(220):
        if not alive.any():
            break
        sel = np.where(alive)[0]
        p = o[None, :] + d[ii[sel]] * tc[sel, None]
        dist, hid = horn_sdf(p)
        hit = dist < np.maximum(0.6, tc[sel] * 0.0004)
        if hit.any():
            t[ii[sel[hit]]] = tc[sel[hit]]
            hitidx[ii[sel[hit]]] = hid[hit]
            alive[sel[hit]] = False
        tc[sel] += dist * 0.9
        gone = tc[sel] > tmax[ii[sel]]
        alive[sel[gone]] = False
    return t, hitidx


def shade_horns(p, d, hid):
    eps = 2.0
    f0, _ = horn_sdf(p)
    nrm = np.stack([horn_sdf(p + np.array([eps, 0, 0]))[0] - f0,
                    horn_sdf(p + np.array([0, eps, 0]))[0] - f0,
                    horn_sdf(p + np.array([0, 0, eps]))[0] - f0], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    lit = np.zeros(len(p))
    for tc in TROUGH_CENTERS:
        L = np.array([np.cos(tc), np.sin(tc), 0.15])
        L /= np.linalg.norm(L)
        lit += np.maximum(nrm @ L, 0)
    lit = 0.12 + 0.55 * lit
    spec = np.maximum(0, 1 - np.abs(np.sum(nrm * d, 1))) ** 4
    base = np.where(hid == 0, 0.42, 0.36)
    base = np.where(hid >= 100, 0.30, base)
    bands = 0.80 + 0.20 * np.sign(np.sin(p[:, 2] / 300.0))
    c = (base * lit * bands + 0.45 * spec)[:, None] * np.array([0.85, 0.88, 0.95])
    return c


def render_dirs(d):
    n = len(d)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    o = EYE
    t = cyl_hit(o, d)
    p = o + d * t[:, None]
    col = np.zeros((n, 3)); dist = t.copy()
    north = p[:, 2] > ZN
    south = p[:, 2] < ZS
    on_cyl = ~(north | south)
    if north.any():
        tn = bowl_hit(o, d[north], ZN, DN, +1)
        dist[north] = tn
    if south.any():
        ts = bowl_hit(o, d[south], ZS, DS, -1)
        dist[south] = ts
    # horns may occlude anything
    th, hid = trace_horns(o, d, dist)
    horn = th < dist
    dist = np.where(horn, th, dist)
    P = o + d * dist[:, None]

    m = on_cyl & ~horn
    if m.any():
        nrm = -np.stack([P[m, 0], P[m, 1], np.zeros(m.sum())], 1) / R
        cosi = np.abs(np.sum(nrm * d[m], 1))
        col[m] = shade_cylinder(P[m], dist[m], cosi)
    m = north & ~horn
    if m.any():
        col[m] = shade_cap(P[m], dist[m], True)
    m = south & ~horn
    if m.any():
        col[m] = shade_cap(P[m], dist[m], False)
    if horn.any():
        col[horn] = shade_horns(P[horn], d[horn], hid[horn])

    T = np.exp(-dist / HAZE_DIST)[:, None]
    col = col * T + HAZE * (1 - T)
    return col


def face_dirs(face, u, v):
    a = 2 * u - 1          # -1 left .. +1 right
    b = 1 - 2 * v          # +1 top .. -1 bottom
    one = np.ones_like(a)
    if face == "posy":   # top: bottom edge touches east face
        return np.stack([-b, one, -a], -1)
    if face == "negy":   # bottom: top edge touches east face
        return np.stack([b, -one, -a], -1)
    if face == "posx":   # east, right-hand side is south
        return np.stack([one, b, -a], -1)
    if face == "negx":   # west, right-hand side is north
        return np.stack([-one, b, a], -1)
    if face == "negz":   # south, right-hand side is west
        return np.stack([-a, b, -one], -1)
    if face == "posz":   # north, right-hand side is east
        return np.stack([a, b, one], -1)


def tonemap(c):
    c = np.clip(c, 0, None)
    c = c / (1 + 0.18 * c)                     # soft roll-off for the suns
    c = c * 1.10
    c = np.clip(c, 0, 1) ** (1 / 1.15)
    return c


FACES = ["posy", "negy", "posx", "negx", "negz", "posz"]

if __name__ == "__main__":
    which = sys.argv[3].split(",") if len(sys.argv) > 3 else FACES
    N = SIZE * SS
    for face in which:
        img = np.zeros((N, N, 3))
        step = 128
        for r0 in range(0, N, step):
            vv, uu = np.mgrid[r0:r0 + step, 0:N]
            u = (uu + 0.5) / N; v = (vv + 0.5) / N
            d = face_dirs(face, u, v).reshape(-1, 3)
            img[r0:r0 + step] = render_dirs(d).reshape(step, N, 3)
            print(face, r0, flush=True, end="\r")
        img = img.reshape(SIZE, SS, SIZE, SS, 3).mean((1, 3))
        img = (tonemap(img) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(f"{OUT}/rama_sky_{face}.png")
        print("done", face)
