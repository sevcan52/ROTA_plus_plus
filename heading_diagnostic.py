"""(1) Doğrulama kümesi kapsama özetini coverage.csv'den hesaplar (makale Tablo 6).
(2) Eşleşen GT–iz çiftlerinde yön farkının dağılımını verir (0°, 90°, 180° kümeleri; duran/hareketli ayrımı).
Kullanım: python heading_diagnostic.py --meta_dir /path/to/meta/validation --tracks_dir /path/to/mctrack_tracks/validation --coverage data/pipe_val/coverage.csv
"""
import argparse, csv, math, os, collections
import numpy as np
import tracks_to_graphs as T

ap = argparse.ArgumentParser()
ap.add_argument("--meta_dir", required=True); ap.add_argument("--tracks_dir", required=True)
ap.add_argument("--coverage", required=True); ap.add_argument("--n_segments", type=int, default=25)
a = ap.parse_args()

agg = collections.defaultdict(collections.Counter)
for r in csv.DictReader(open(a.coverage)):
    for k in ["gt_obs", "matched_obs", "track_obs", "false_obs", "unique_gt", "unique_tracks", "id_switches", "fragments", "yaw_pairs", "yaw_ok"]:
        if r.get(k, "") != "":
            agg[r["class"]][k] += int(float(r[k]))
print("== Kapsama (Tablo 6)")
print("sınıf      GT ajan  iz      kaçırma  sahte   switch/iz  fragment/GT  yön<30°")
for c in ["vehicle", "pedestrian", "cyclist"]:
    x = agg[c]
    print(f"{c:10s} {x['unique_gt']:7d} {x['unique_tracks']:7d}  {1 - x['matched_obs'] / max(x['gt_obs'], 1):6.1%}  "
          f"{x['false_obs'] / max(x['track_obs'], 1):6.1%}  {x['id_switches'] / max(x['unique_tracks'], 1):8.3f}  "
          f"{x['fragments'] / max(x['unique_gt'], 1):10.3f}  {x['yaw_ok'] / max(x['yaw_pairs'], 1):6.1%}")

print("\n== Yön farkı dağılımı (eşleşen çiftler, |Δyaw| derece)")
segs = sorted(T.segment_key(f, "gt_", ".npz") for f in os.listdir(os.path.join(a.meta_dir, "gt")) if f.endswith(".npz"))[:a.n_segments]
bins = {nt: {"duran": collections.Counter(), "hareketli": collections.Counter()} for nt in T.TARGET_NTYPES}
for seg in segs:
    ts, ego_mats, gt_bb, gt_ids, gt_tp = T.load_meta(a.meta_dir, seg)
    tracks = T.load_tracks(a.tracks_dir, seg)
    n = min(len(ts), len(ego_mats), len(gt_bb)); ts = ts[:n]
    ego, gt_s, gt_t, trk_s, trk_t, m_gt, m_tr = T.build_series_and_matches(ts, ego_mats[:n], gt_bb, gt_ids, gt_tp, tracks, 50.0, 0.0)
    for f in range(2, n):
        for g, tk in m_gt[f].items():
            s = gt_s[g]
            if not (s.present[f] and s.present[f - 2]):
                continue
            sp = math.hypot(s.x[f] - s.x[f - 2], s.y[f] - s.y[f - 2]) / max(ts[f] - ts[f - 2], 1e-3)
            d = abs(math.degrees(T.wrap_angle(trk_s[tk].yaw[f] - s.yaw[f])))
            b = "0" if d < 30 else ("180" if d > 150 else ("90" if 60 < d < 120 else "diğer"))
            bins[gt_t[g]]["hareketli" if sp > 1.5 else "duran"][b] += 1
for nt in T.TARGET_NTYPES:
    for st in ["duran", "hareketli"]:
        c = bins[nt][st]; tot = sum(c.values())
        if tot:
            print(f"{T.CLS_DIR[nt]:10s} {st:9s} n={tot:6d}  " + "  ".join(f"{k}°:{c[k] / tot:5.1%}" for k in ["0", "90", "180", "diğer"]))
