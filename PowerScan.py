"""
PowerScan: reproduksi seluruh angka eksperimen di artikel.

Pemakaian:
    python PowerScan_Comparison.py Dataset_Perum_Tiban_Bukit_Asri.csv tabel3        # Table 3 (8 konfigurasi, termasuk window 72)
    python PowerScan_Comparison.py Dataset_Perum_Tiban_Bukit_Asri.csv holdout       # perbandingan IF, LOF, One-Class SVM (fitur dasar)
    python PowerScan_Comparison.py Dataset_Perum_Tiban_Bukit_Asri.csv fitur         # fitur tambahan, dipilih di Agustus
    python PowerScan_Comparison.py Dataset_Perum_Tiban_Bukit_Asri.csv sensitivitas  # F1 menurut contamination

Protokol holdout: fit Mei-Juli, skor Agustus -> pilih setelan (F1 gabungan tertinggi);
fit ulang Mei-Agustus; uji sekali pada September-Oktober. Seed tetap (random_state=42, bootstrap seed=42).
Pemilihan setelan dan fitur hanya memakai Agustus. Uji Sep-Okt tidak dipakai untuk memilih.
"""
import sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score
from scipy.stats import wilcoxon

CSV = sys.argv[1] if len(sys.argv) > 1 else 'Dataset_Perum_Tiban_Bukit_Asri.csv'
PART = sys.argv[2] if len(sys.argv) > 2 else 'holdout'
BASE = ['Global_active_power', 'Voltage', 'Global_intensity', 'rolling_mean', 'rolling_std', 'gap_from_rolling_mean', 'hour', 'night_indicator']


def load(window=24):
    df = pd.read_csv(CSV, sep=';', decimal=',')
    df['ts'] = pd.to_datetime(df.Date + ' ' + df.Time, dayfirst=True)
    out = {}
    for h, g in df.groupby('House_ID'):
        g = g.sort_values('ts').copy()
        g['hour'] = g.ts.dt.hour
        g['night_indicator'] = (g.hour < 6).astype(int)
        x = g.Global_active_power
        g['rolling_mean'] = x.rolling(window, min_periods=1).mean()
        g['rolling_std'] = x.rolling(window, min_periods=1).std().fillna(0)
        g['gap_from_rolling_mean'] = x - g.rolling_mean
        g['month'] = g.ts.dt.month
        # fitur tambahan (hanya memakai data masa lalu)
        for w in (72, 168):
            g[f'rm{w}'] = x.rolling(w, min_periods=1).mean()
            g[f'gap{w}'] = x - g[f'rm{w}']
        sh = x.shift(24).rolling(168, min_periods=24).mean()
        g['same_hour_mean'] = sh.fillna(g.rolling_mean)
        g['gap_same_hour'] = x - g.same_hour_mean
        g['ratio168'] = x / (g.rm168 + 1e-6)
        g['level_change'] = g.rolling_mean - g.rm168
        g['hsin'] = np.sin(2 * np.pi * g.hour / 24)
        g['hcos'] = np.cos(2 * np.pi * g.hour / 24)
        g['weekend'] = (g.ts.dt.dayofweek >= 5).astype(int)
        out[h] = g.reset_index(drop=True)
    return out


SETS = {
    'A_base': BASE,
    'B_window72_168': BASE + ['rm72', 'rm168', 'gap72', 'gap168'],
    'C_same_hour': BASE + ['same_hour_mean', 'gap_same_hour'],
    'D_trend': BASE + ['rm168', 'ratio168', 'level_change'],
    'E_cyclic_time': [c for c in BASE if c != 'hour'] + ['hsin', 'hcos', 'weekend'],
    'F_all': [c for c in BASE if c != 'hour'] + ['rm72', 'rm168', 'gap72', 'gap168', 'same_hour_mean', 'gap_same_hour', 'ratio168', 'level_change', 'hsin', 'hcos', 'weekend'],
}
GRID = {
    'IF': [dict(c=c, n=n) for c in (0.02, 0.05, 0.08, 0.10) for n in (100, 150, 250)],
    'LOF': [dict(c=c, k=k) for c in (0.02, 0.05, 0.08, 0.10) for k in (10, 20, 35, 50)],
    'OCSVM': [dict(c=c, gamma=gm) for c in (0.02, 0.05, 0.08, 0.10) for gm in (0.1, 0.5, 'scale')],
}
ALL = [5, 6, 7, 8, 9, 10]


def mk(method, cfg, novelty=True):
    if method == 'IF': return IsolationForest(n_estimators=cfg['n'], contamination=cfg['c'], random_state=42)
    if method == 'LOF': return LocalOutlierFactor(n_neighbors=cfg['k'], contamination=cfg['c'], novelty=novelty)
    return OneClassSVM(nu=cfg['c'], kernel='rbf', gamma=cfg['gamma'])


def prf(y, p):
    return precision_score(y, p, zero_division=0), recall_score(y, p, zero_division=0), f1_score(y, p, zero_division=0)


def run(data, method, cfg, trm, tem, cols=BASE, insample=False):
    """Kembalikan (y, prediksi, waktu, rumah) gabungan semua rumah."""
    ys, ps, ts, hs = [], [], [], []
    for h, g in data.items():
        tr = g[g.month.isin(trm)]
        te = tr if insample else g[g.month.isin(tem)]
        sc = MinMaxScaler().fit(tr[cols]); Xtr = sc.transform(tr[cols])
        if insample and method == 'LOF':
            p = (mk(method, cfg, novelty=False).fit_predict(Xtr) == -1).astype(int)
        else:
            p = (mk(method, cfg).fit(Xtr).predict(sc.transform(te[cols])) == -1).astype(int)
        ys.append(te.Is_Anomaly.values); ps.append(p); ts.append(te.ts.values); hs += [h] * len(te)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ts), np.array(hs)


def tabel3():
    print("TABLE 3: IF, seri lengkap in-sample, dan F1 Oktober (latih Mei-Agustus, uji Oktober)")
    print("No  contam  n_est  window | Precision Recall F1-score | Oct F1")
    cfgs = [(0.002, 150, 24), (0.005, 150, 24), (0.02, 150, 24), (0.05, 150, 24), (0.08, 150, 24),
            (0.10, 150, 24), (0.10, 250, 24), (0.10, 150, 72)]
    cache = {}
    for i, (c, n, w) in enumerate(cfgs, 1):
        if w not in cache: cache[w] = load(w)
        d = cache[w]; cfg = dict(c=c, n=n)
        y, p, _, _ = run(d, 'IF', cfg, ALL, None, insample=True); P, R, F = prf(y, p)
        yo, po, _, _ = run(d, 'IF', cfg, [5, 6, 7, 8], [10]); fo = prf(yo, po)[2]
        print(f"{i:<3} {c:<7} {n:<6} {w:<6} | {P:.3f}     {R:.3f}  {F:.3f}    | {fo:.3f}")


def holdout(data, verbose=True):
    E1, rows = {}, {}
    for method, grid in GRID.items():
        val = []
        for cfg in grid:
            y, p, _, _ = run(data, method, cfg, [5, 6, 7], [8]); val.append((prf(y, p)[2], cfg))
        best = max(val, key=lambda x: x[0]); cfg = best[1]
        y, p, ts, hs = run(data, method, cfg, [5, 6, 7, 8], [9, 10]); P, R, F = prf(y, p)
        mon = pd.DatetimeIndex(ts).month.values
        ph = {h: prf(y[hs == h], p[hs == h])[2] for h in data}
        E1[method] = dict(cfg=cfg, val=best[0], P=P, R=R, F1=F, per_house=ph)
        rows[method] = (y, p, ts)
        if verbose:
            print(f"{method}: setelan {cfg} | F1 validasi {best[0]:.3f} | uji Sep-Okt P {P:.3f} R {R:.3f} F1 {F:.3f} | "
                  f"Sep {prf(y[mon == 9], p[mon == 9])[2]:.3f} Okt {prf(y[mon == 10], p[mon == 10])[2]:.3f} | "
                  f"F1 rata-rata rumah {np.mean(list(ph.values())):.3f}", flush=True)
    return E1, rows


def bootstrap_pair(rows, a, b, B=2000, seed=42):
    ya, pa, ts = rows[a]; yb, pb, _ = rows[b]
    days = pd.DatetimeIndex(ts).normalize().values; ud = np.unique(days)
    cnt = lambda y, p: np.array([[(y[days == d] & p[days == d]).sum(), ((1 - y[days == d]) & p[days == d]).sum(),
                                  (y[days == d] & (1 - p[days == d])).sum()] for d in ud])
    ca, cb = cnt(ya, pa), cnt(yb, pb)
    f1c = lambda c: 2 * c.sum(0)[0] / (2 * c.sum(0)[0] + c.sum(0)[1] + c.sum(0)[2])
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(B):
        i = rng.integers(0, len(ud), len(ud)); diffs.append(f1c(ca[i]) - f1c(cb[i]))
    return f1c(ca) - f1c(cb), np.percentile(diffs, [2.5, 97.5])


def holdout_full():
    data = load(); E1, rows = holdout(data)
    for a in ('LOF', 'OCSVM'):
        d, ci = bootstrap_pair(rows, a, 'IF')
        w = sum(E1[a]['per_house'][h] > E1['IF']['per_house'][h] for h in data)
        pw = wilcoxon([E1[a]['per_house'][h] for h in data], [E1['IF']['per_house'][h] for h in data], alternative='greater').pvalue
        print(f"{a} - IF: {d:+.3f}  IK95% [{ci[0]:.3f}, {ci[1]:.3f}] | lebih tinggi di {w}/10 rumah | Wilcoxon satu sisi p={pw:.3f}")
    print("In-sample (seri lengkap), setelan terbaik tiap metode:")
    for m, grid in GRID.items():
        best = max(((prf(*run(data, m, cfg, ALL, None, insample=True)[:2]), cfg) for cfg in grid), key=lambda x: x[0][2])
        print(f"  {m}: {best[1]} P {best[0][0]:.3f} R {best[0][1]:.3f} F1 {best[0][2]:.3f}")


def fitur():
    data = load(); E1, rows = holdout(data, verbose=False)
    base_cfg = {'IF': dict(n=150), 'LOF': dict(k=20), 'OCSVM': dict(gamma='scale')}
    for m in ('IF', 'LOF', 'OCSVM'):
        val = {}
        for sn, cols in SETS.items():
            for c in (0.01, 0.02, 0.05, 0.08, 0.10):
                cfg = dict(base_cfg[m]); cfg['c'] = c
                y, p, _, _ = run(data, m, cfg, [5, 6, 7], [8], cols); val[(sn, c)] = prf(y, p)[2]
        (bs, bc) = max(val, key=val.get); cfg = dict(base_cfg[m]); cfg['c'] = bc
        y, p, ts, hs = run(data, m, cfg, [5, 6, 7, 8], [9, 10], SETS[bs]); P, R, F = prf(y, p)
        mon = pd.DatetimeIndex(ts).month.values; ph = {h: prf(y[hs == h], p[hs == h])[2] for h in data}
        print(f"{m}: dipilih di Agustus -> {bs}, c={bc}, F1 validasi {val[(bs, bc)]:.3f} | uji Sep-Okt P {P:.3f} R {R:.3f} F1 {F:.3f} | "
              f"Sep {prf(y[mon == 9], p[mon == 9])[2]:.3f} Okt {prf(y[mon == 10], p[mon == 10])[2]:.3f} | rata-rata rumah {np.mean(list(ph.values())):.3f}", flush=True)
        rows[m + '_ext'] = (y, p, ts)
    for a, b in [('IF_ext', 'IF'), ('OCSVM_ext', 'OCSVM'), ('LOF', 'OCSVM_ext')]:
        d, ci = bootstrap_pair(rows, a, b)
        print(f"{a} - {b}: {d:+.3f}  IK95% [{ci[0]:.3f}, {ci[1]:.3f}]")


def sensitivitas():
    data = load(); base = {'IF': dict(n=150), 'LOF': dict(k=20), 'OCSVM': dict(gamma='scale')}
    for m in ('IF', 'LOF', 'OCSVM'):
        print(m)
        for c in (0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15):
            cfg = dict(base[m]); cfg['c'] = c
            y, p, _, _ = run(data, m, cfg, [5, 6, 7, 8], [9, 10]); yo, po, _, _ = run(data, m, cfg, [5, 6, 7, 8], [10])
            yv, pv, _, _ = run(data, m, cfg, [5, 6, 7], [8])
            print(f"    c={c}: Sep-Okt {prf(y, p)[2]:.3f} | Okt {prf(yo, po)[2]:.3f} | validasi Agu {prf(yv, pv)[2]:.3f}")


if __name__ == '__main__':
    t0 = time.time()
    {'tabel3': tabel3, 'holdout': holdout_full, 'fitur': fitur, 'sensitivitas': sensitivitas}[PART]()
    print(f"selesai {time.time() - t0:.0f} detik")
