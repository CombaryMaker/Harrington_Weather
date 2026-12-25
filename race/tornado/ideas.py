from hfeats import *
def idx_():
    M_ = {m: i + 1 for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}; w = {}
    for l in open('wk.txt'):
        a = l[:10].strip()
        if len(a) == 9 and a[2:5] in M_: v = l[10:].replace('-', ' -').split(); w[dtm.date(int(a[5:]), M_[a[2:5]], int(a[:2])).toordinal()] = [float(v[q]) for q in (1, 3, 5, 7)]
    k = np.array(sorted(w)); r = {}
    for l in open('romi.txt'):
        a = l.split()
        try: r[dtm.date(int(a[0]), int(a[1]), int(a[2])).toordinal()] = (float(a[4]), float(a[5]))
        except Exception: pass
    return k, np.array([w[x] for x in k]), r
WK, WV, RM_ = idx_()
KX = [k for k in RING]
def ideas(a):
    """(a) neighbours (b) globe (c) layers and angles (d) portions of the storm area"""
    d = dtm.date.fromordinal(int(day[a])); z = np.load(f'h40/{d:%Y%m%d}.npz'); u = np.maximum(z['u'].astype(np.float32) / 4, 0); e = np.nan_to_num(z['e'].astype(np.float32)); o = []; add = lambda v: o.append(v[jj, ii])
    cap, cin, s1 = e[:, 0, 0], e[:, 1, 0], e[:, 3, 0]; U6, V6, U1, V1 = e[:, 5, 0], e[:, 6, 0], e[:, 7, 0], e[:, 8, 0]; sh = np.hypot(U6, V6); lcl = 125 * np.maximum(e[:, 11, 0] - e[:, 10, 0], 0); stp = np.clip(cap, 0, 6000) / 1500 * np.clip((2000 - lcl) / 1000, 0, 1) * np.clip(s1, 0, 900) / 150 * np.where(sh < 12.5, 0, np.minimum(sh / 20, 1.5)) * np.clip((200 + cin) / 150, 0, 1)
    A = np.log1p(stp.max(0)); R = np.log1p(u[:, :, 0].max(1).mean(0))
    for v in (A, R):                                                                  # (a)
        for k in KX: add(convolve(v, k) / k.sum() - v)
    i = np.searchsorted(WK, d.toordinal() - 8) - 1; o += [np.full(n, x) for x in WV[i]]; q = next((RM_[d.toordinal() - g] for g in range(8, 30) if d.toordinal() - g in RM_), (np.nan, np.nan)); o += [np.full(n, x) for x in (*q, np.hypot(*q))]   # (b)
    t = stp.argmax(0); T = lambda f: np.take_along_axis(f, t[None], 0)[0]; a6, a1 = np.arctan2(T(V6), T(U6)), np.arctan2(T(V1), T(U1)); add(np.cos(a1 - a6)); add(np.sin(a1 - a6)); add(np.cos(a6)); add(np.sin(a6)); add(T(np.hypot(U1, V1)) / np.maximum(T(sh), 3)); add(T(e[:, 4, 0]) - T(s1)); add((e[3, 10, 0] - e[0, 10, 0])); add((e[3, 3, 0] - e[0, 3, 0])); add(t.astype(np.float32)); add(e[:, 2, 0].max(0) - cap.max(0))   # (c)
    w = np.log1p(np.nan_to_num(u).max(1)[:, 0].mean(0)) + A; w = np.maximum(w - .5, 0) + 1e-4; Y_, X_ = np.mgrid[0:81, 0:138].astype(np.float32)
    for s in (4, 9):                                                                  # (d) the storm area around a point: its middle, along and across the shear, how compact it is
        g = lambda v: gaussian_filter(v, s); W = g(w); mx, my = g(w * X_) / W - X_, g(w * Y_) / W - Y_; ux, uy = g(w * T(U6)) / W, g(w * T(V6)) / W; m = np.maximum(np.hypot(ux, uy), 1); add((mx * ux + my * uy) / m); add((-mx * uy + my * ux) / m); add(np.log(W)); add(w / W); add(maximum_filter(w, 2 * s + 1) - w)
    return np.stack(o, 1).astype(np.float32)
