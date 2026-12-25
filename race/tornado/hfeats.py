from feats import *
HN = []
def hrrr_feats(a):
    """storm-model layer of day index a: rotation of three runs (time-lagged ensemble), tornado environment, both matched hour by hour, several area sizes"""
    d = dtm.date.fromordinal(int(day[a])); z = np.load(f'h40/{d:%Y%m%d}.npz'); u = z['u'].astype(np.float32) / 4; e = z['e'].astype(np.float32); u[u < 0] = np.nan; o, nm = [], []
    G = lambda v, s: gaussian_filter(np.nan_to_num(v), s) if s else np.nan_to_num(v)
    def add(k, v): o.append(v[jj, ii]); nm.append(k)
    cap = np.nan_to_num(e[:, 0, 0]); cin = np.nan_to_num(e[:, 1, 0]); s1 = np.nan_to_num(e[:, 3, 0]); s3 = np.nan_to_num(e[:, 4, 0]); sh6 = np.hypot(e[:, 5, 0], e[:, 6, 0]); sh1 = np.hypot(e[:, 7, 0], e[:, 8, 0]); td, t = e[:, 10, 0], e[:, 11, 0]; lcl = 125 * np.maximum(t - td, 0); cm, sm = np.nan_to_num(e[:, 0, 1]), np.nan_to_num(e[:, 3, 1])
    stp = np.nan_to_num(np.clip(cap, 0, 6000) / 1500 * np.clip((2000 - lcl) / 1000, 0, 1) * np.clip(s1, 0, 900) / 150 * np.where(sh6 < 12.5, 0, np.minimum(sh6 / 20, 1.5)) * np.clip((200 + cin) / 150, 0, 1)); stx = np.nan_to_num(np.clip(cm, 0, 6000) / 1500 * np.clip((2000 - lcl) / 1000, 0, 1) * np.clip(sm, 0, 900) / 150 * np.where(sh6 < 12.5, 0, np.minimum(sh6 / 20, 1.5)))
    for q, h in enumerate(('18', '21', '00', '03')): add('stp' + h, stp[q])
    for s in (1, 3): add(f'stpmax_s{s}', G(stp.max(0), s))
    add('stpx', stx.max(0)); add('capemax', cap.max(0)); add('cinbest', cin.max(0)); add('srh1max', s1.max(0)); add('srh3max', s3.max(0)); add('shear6max', np.nan_to_num(sh6).max(0)); add('shear1max', np.nan_to_num(sh1).max(0)); add('tdmax', np.nan_to_num(td).max(0)); add('lclmin', np.nan_to_num(lcl, nan=3000).min(0)); add('dtd', np.nan_to_num(td[2] - td[0])); add('ehi', (np.clip(cap, 0, 6000) * np.clip(s1, 0, 900) / 160000).max(0))
    EH = np.stack([stp[min(int(round((h - 18) / 3)), 3) if h >= 18 else 0] for h in range(15, 31)]); SH = np.stack([s1[min(int(round((h - 18) / 3)), 3) if h >= 18 else 0] for h in range(15, 31)])
    for f, F, T in ((0, 'uh25', (25, 75, 150)), (1, 'uh03', (15, 40, 80))):
        M = np.nanmax(np.where(np.isnan(u[:, :, f]), -1, u[:, :, f]), 1)                         # run x cells, day's maximum
        have = [k for k in range(3) if (M[k] >= 0).any()] or [0]; M = np.maximum(M, 0)
        add(F + '_11', M[2]); add(F + '_mean', M[have].mean(0)); add(F + '_min', M[have].min(0))
        for thr in T:
            for s in (1, 2, 4): add(f'{F}_p{thr}_s{s}', np.mean([G((M[k] >= thr).astype(np.float32), s) for k in have], 0))
        m = np.stack([np.nanmax(np.nan_to_num(u[k, :, f]) * np.minimum(EH, 8), 0) for k in have]); p = np.stack([np.nanmax(np.nan_to_num(u[k, :, f]) * (EH >= 1), 0) for k in have])
        for s in (0, 1, 2, 4): add(f'{F}xstp_s{s}', G(np.log1p(m).mean(0), s))
        for s in (1, 2): add(f'{F}|stp1_s{s}', np.mean([G((x >= T[1]).astype(np.float32), s) for x in p], 0))
        n_h = np.stack([(np.nan_to_num(u[k, :, f]) >= T[1]).sum(0) for k in have]).mean(0); add(F + '_hours', G(n_h, 1)); add(F + '_night', np.nanmax(np.nan_to_num(u[have][:, 9:, f]), (0, 1)))
    add('day_uh', np.full((81, 138), np.log1p((np.nan_to_num(u[:, :, 0]).max((0, 1)) >= 75).sum()))); add('day_stp', np.full((81, 138), np.log1p((stp.max(0) >= 1).sum()))); global HN; HN = nm
    return np.stack(o, 1).astype(np.float32)
