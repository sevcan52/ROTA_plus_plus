"""Gerçek veriyle sızıntı testi (tracks_to_graphs.py).
Bir segment ve çapa frame'i t için grafı üretir; t'den SONRAKİ tüm GT kutularını, iz kutularını ve ego
pozlarını rastgele bozup grafı yeniden üretir. Model girdileri (obs, obs_mask, feat, cur_xy, cur_yaw ve
ego özellikleri) birebir aynı kalmalıdır; yalnızca fut/fut_mask değişebilir.
Kullanım:
  python test_causality.py --meta_dir /path/to/meta/validation \
      --tracks_dir /path/to/mctrack_tracks/validation [--segment SEG] [--anchors 20 60 100]
"""
import argparse, copy, os
import numpy as np
import tracks_to_graphs as T

INPUT_KEYS = ["obs", "obs_mask", "feat", "cur_xy", "cur_yaw"]   # modelin gördüğü girdiler
# "id": segment içi sıra numarası (modele girmez); gelecekte yarıçapa giren ajan sayısı değişince kayabilir

def perturb_after(t0, ego_mats, gt_bb, tracks, rng):
    ego_mats = copy.deepcopy(ego_mats); gt_bb = copy.deepcopy(gt_bb); tracks = copy.deepcopy(tracks)
    for f in range(t0 + 1, len(ego_mats)):
        ego_mats[f] = np.array(ego_mats[f], dtype=float); ego_mats[f][0:2, 3] += rng.normal(0, 3, 2)
    for f in range(t0 + 1, len(gt_bb)):
        b = np.array(gt_bb[f], dtype=float)
        if b.size:
            b[:, 0:2] += rng.normal(0, 3, (len(b), 2)); b[:, 3] += rng.normal(0, 1, len(b))
        gt_bb[f] = b
    for nt, v in tracks.items():
        if v is None:
            continue
        ids, bb = v; bb = list(bb)
        for f in range(t0 + 1, len(bb)):
            b = np.array(bb[f], dtype=float)
            if b.size:
                b = b.reshape(len(b), -1); b[:, 0:2] += rng.normal(0, 3, (len(b), 2)); b[:, 3] += rng.normal(0, 1, len(b))
            bb[f] = b
        tracks[nt] = (ids, bb)
    return ego_mats, gt_bb, tracks

def graphs_at(t, data, configs, radius, t_obs, t_fut, min_score):
    ts, ego_mats, gt_bb, gt_ids, gt_tp, tracks = data
    ego, gt_s, gt_t, trk_s, trk_t, m_gt, m_tr = T.build_series_and_matches(
        ts, ego_mats, gt_bb, gt_ids, gt_tp, tracks, radius, min_score)
    gid2int = {g: i + 1 for i, g in enumerate(sorted(gt_s))}
    tk2int = {k: i + 1 for i, k in enumerate(sorted(trk_s))}
    out = {}
    for cfg in configs:
        nodes = []
        if cfg == "gt":
            nodes = [(gt_t[g], gid2int[g], s, s) for g, s in gt_s.items() if s.present[t]]
        elif cfg == "gtsel":
            nodes = [(gt_t[g], gid2int[g], gt_s[g], gt_s[g]) for g in m_gt[t]]
        elif cfg == "gtid":
            nodes = [(gt_t[g], gid2int[g], T.composed_series(g, gt_s[g], trk_s, m_gt, ts), gt_s[g]) for g in m_gt[t]]
        elif cfg == "full":
            for k, s in trk_s.items():
                if s.present[t]:
                    g = m_tr[t].get(k)
                    nodes.append((trk_t[k], tk2int[k], s, gt_s.get(g) if g is not None else None))
        out[cfg] = T.build_graph(nodes, ego, t, t_obs, t_fut, ts)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_dir", required=True); ap.add_argument("--tracks_dir", required=True)
    ap.add_argument("--segment", default=None); ap.add_argument("--anchors", type=int, nargs="+", default=[20, 60, 100])
    ap.add_argument("--smooth", type=int, default=2)
    a = ap.parse_args()
    T.SMOOTH_HALF_WIN = a.smooth
    segs = sorted(T.segment_key(f, "gt_", ".npz") for f in os.listdir(os.path.join(a.meta_dir, "gt")) if f.endswith(".npz"))
    seg = a.segment or segs[0]
    ts, ego_mats, gt_bb, gt_ids, gt_tp = T.load_meta(a.meta_dir, seg)
    tracks = T.load_tracks(a.tracks_dir, seg)
    n = min(len(ts), len(ego_mats), len(gt_bb)); ts = ts[:n]
    rng = np.random.default_rng(0)
    configs = ["gt", "gtsel", "gtid", "full"]
    ok_all = True
    for t in a.anchors:
        if t < 9 or t + 80 >= n:
            print(f"t={t}: segment dışında, atlandı"); continue
        base = graphs_at(t, (ts, ego_mats, gt_bb, gt_ids, gt_tp, tracks), configs, 50.0, 10, 80, 0.0)
        pe, pg, ptr = perturb_after(t, ego_mats, gt_bb, tracks, rng)
        pert = graphs_at(t, (ts, pe, pg, gt_ids, gt_tp, ptr), configs, 50.0, 10, 80, 0.0)
        for cfg in configs:
            g0, g1 = base[cfg], pert[cfg]
            if g0 is None and g1 is None:
                continue
            same, fut_changed = True, False
            for nt in g0.ntypes:
                if g0.num_nodes(nt) != g1.num_nodes(nt):
                    same = False; continue
                for k in INPUT_KEYS:
                    if not np.array_equal(g0.nodes[nt].data[k].numpy(), g1.nodes[nt].data[k].numpy()):
                        same = False; print(f"   FARK: t={t} {cfg} {nt} {k}")
                if not np.array_equal(g0.nodes[nt].data["id"].numpy(), g1.nodes[nt].data["id"].numpy()):
                    print(f"   bilgi: t={t} {cfg} {nt} id numaraları kaydı (model girdisi değil)")
                if g0.num_nodes(nt) and not np.array_equal(g0.nodes[nt].data["fut"].numpy(), g1.nodes[nt].data["fut"].numpy()):
                    fut_changed = True
            ok_all &= same
            print(f"t={t:4d} {cfg:6s}: girdiler {'AYNI' if same else 'DEĞİŞTİ'} | etiketler {'değişti' if fut_changed else 'aynı'}")
    print("\nSONUÇ:", "SIZINTI YOK — girdiler gelecekten bağımsız" if ok_all else "SIZINTI VAR — yukarıdaki farklara bakın")

if __name__ == "__main__":
    main()
