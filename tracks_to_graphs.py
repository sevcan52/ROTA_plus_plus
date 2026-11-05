"""
tracks_to_graphs.py
-------------------
CenterPoint + MCTrack çıktılarından, waymo_to_graphs.py ile AYNI ŞEMADA graf pencereleri üretir
(train.py / model.py değişmeden çalışır) ve GT-track eşleştirmesinden kapsama metrikleri çıkarır.

Girdi dosyaları (segment adıyla eşlenir):
  meta_dir/ts_info/ts_<segment>.json      frame zaman damgaları (µs)
  meta_dir/ego_info/ego_<segment>.npz     ego_infos (T,1,16): [f,0,0] = ego2global 4x4
  meta_dir/gt/gt_<segment>.npz            bboxes[f][k] = [x_g, y_g, z_g, yaw_g, l, w, h]; ids (GT string); types (1/2/4)
  tracks_dir/{vehicle,pedestrian,cyclist}/{cls}_<segment>.npz
                                          ids[f] = track id listesi; bboxes[f][k] = [x_g, y_g, z_g, yaw, w, l, h, skor]
                                          (yaw nuScenes kuralı: waymo_heading = yaw + π/2; CenterPoint 180° çevirmeleri
                                           hız yönüyle düzeltilir)

Konfigürasyonlar (hata kaynağı ayrıştırma):
  gt    : düğümler = t anında GT ajanlar; geçmiş + gelecek GT            (referans; kinematik sonlu farkla)
  gtsel : düğümler = t anında ALGILANAN (eşleşen) GT ajanlar; geçmiş GT  (ajan seçimi etkisi)
  gtid  : düğümler gtsel ile aynı; geçmiş = o GT'ye eşleşen TRACK konumları (lokalizasyon etkisi; kimlik kehaneti)
  full  : düğümler = t anında track'ler; geçmiş track; gelecek = eşleşen GT (tam boru hattı; takip hataları dahil)

Kullanım:
  python tracks_to_graphs.py \
    --meta_dir /path/to/meta/validation \
    --tracks_dir /path/to/mctrack_tracks/validation \
    --output_dir ./data/pipe_val --configs gt gtsel gtid full

  python tracks_to_graphs.py \
    --meta_dir /path/to/meta/training \
    --tracks_dir /path/to/mctrack_tracks/training \
    --output_dir ./data/pipe_train --configs gt gtsel gtid full

Çıktı: output_dir/<config>/<segment>.bin  +  output_dir/coverage.csv (segment × sınıf kapsama metrikleri)
"""

import os
import json
import math
import time
import argparse
import collections

import numpy as np
import torch as th
import dgl

from waymo_to_graphs import (EGO, VEH, PED, CYC, NTYPES, TARGET_NTYPES, CANONICAL_ETYPES,
                             FEAT_NUM, wrap_angle, complete_bipartite)

CLS_DIR = {VEH: "vehicle", PED: "pedestrian", CYC: "cyclist"}
_EGO_WARNED = False
WAYMO_TYPE_TO_NTYPE = {1: VEH, 2: PED, 4: CYC}
MATCH_THR = {VEH: 2.0, PED: 1.0, CYC: 1.5}      # BEV merkez mesafesi (m)
SMOOTH_HALF_WIN = 2                              # kinematik türev için konum yumuşatma yarı-penceresi (0 = kapalı)
MAX_GAP = 3                                      # sonlu fark için izin verilen frame boşluğu


# ----------------------------------------------------------------------------- seri
class Series:
    """Bir ajanın T frame'lik izi (yalnızca yarıçap içi frame'ler 'present')."""
    __slots__ = ("present", "x", "y", "yaw", "vx", "vy", "ax", "ay", "F", "P", "XY")

    def __init__(self, T):
        self.present = np.zeros(T, dtype=bool)
        self.x = np.zeros(T); self.y = np.zeros(T); self.yaw = np.zeros(T)
        self.vx = np.zeros(T); self.vy = np.zeros(T)
        self.ax = np.zeros(T); self.ay = np.zeros(T)
        self.F = self.P = self.XY = None

    def finalize(self):
        """Özellik matrisi (T, 8) ve maskeyi önceden kurar; pencere doldurma numpy dilimlemesiyle yapılır."""
        self.F = np.stack([self.x, self.y, self.vx, self.vy,
                           np.cos(self.yaw), np.sin(self.yaw), self.ax, self.ay], 1).astype(np.float32)
        self.P = self.present.astype(np.float32)
        self.F *= self.P[:, None]
        self.XY = np.stack([self.x, self.y], 1).astype(np.float32) * self.P[:, None]

    def kinematics(self, ts, fix_heading=False, backward=False):
        """NEDENSEL kinematik hazırlığı (gelecek frame'ler kullanılmaz).
        backward=True (ego): hız/ivme ardışık pozlardan geri farkla, tüm iz boyunca
            (v_f = (p_f - p_{f-1}) / dt; GT graf üreticisindeki ego ile aynı tanım).
        backward=False (ajanlar): hız/ivme burada HESAPLANMAZ; her pencerede yalnızca
            gözlem aralığındaki konumlardan window_obs() ile hesaplanır.
        fix_heading: CenterPoint 180° yön çevirmesi, f ve önceki konumlardan elde edilen
            geri-fark hızına göre düzeltilir (f-2 varsa iki adımlık taban, yoksa f-1)."""
        idx = np.flatnonzero(self.present)
        if backward and idx.size:
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a <= MAX_GAP:
                    dt = max(ts[b] - ts[a], 1e-3)
                    self.vx[b] = (self.x[b] - self.x[a]) / dt
                    self.vy[b] = (self.y[b] - self.y[a]) / dt
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a <= MAX_GAP:
                    dt = max(ts[b] - ts[a], 1e-3)
                    self.ax[b] = (self.vx[b] - self.vx[a]) / dt
                    self.ay[b] = (self.vy[b] - self.vy[a]) / dt
            if idx.size > 1:                       # ilk frame: tanımsız geri fark -> sonrakini kopyala
                self.vx[idx[0]], self.vy[idx[0]] = self.vx[idx[1]], self.vy[idx[1]]
                self.ax[idx[0]], self.ay[idx[0]] = self.ax[idx[1]], self.ay[idx[1]]
        if fix_heading:                      # CenterPoint 180° heading çevirmesi (nedensel hız ile)
            for f in idx:
                prev = f - 2 if f - 2 >= 0 and self.present[f - 2] else (f - 1 if f - 1 >= 0 and self.present[f - 1] else None)
                if prev is None:
                    continue
                dt = max(ts[f] - ts[prev], 1e-3)
                vx, vy = (self.x[f] - self.x[prev]) / dt, (self.y[f] - self.y[prev]) / dt
                if math.hypot(vx, vy) > 1.5 and math.cos(self.yaw[f] - math.atan2(vy, vx)) < 0:
                    self.yaw[f] = wrap_angle(self.yaw[f] + math.pi)
        self.finalize()


def window_obs(s, t, t_obs, ts, smooth=None):
    """Bir pencerenin gözlem özellikleri (t_obs, 8) ve maskesi (t_obs,).
    Hız/ivme YALNIZCA {t-t_obs+1, ..., t} aralığındaki konumlardan hesaplanır (nedensel):
    aralık içindeki kesintisiz parçalarda (boşluk <= MAX_GAP) konumlar yarı-pencere w ile
    hareketli ortalamayla yumuşatılır (parça uçlarında tek-yansıtma), ardından np.gradient
    (içeride merkezi fark, uçlarda tek yönlü fark) uygulanır. t anındaki türev yalnızca
    t ve öncesindeki konumlara dayanır. smooth=0 -> yumuşatmasız sonlu fark."""
    if smooth is None:
        smooth = SMOOTH_HALF_WIN
    lo = t - t_obs + 1
    F = s.F[lo:t + 1].copy()
    P = s.P[lo:t + 1].copy()
    F[:, 2:4] = 0.0; F[:, 6:8] = 0.0
    idx = np.flatnonzero(P > 0)
    if idx.size >= 2:
        runs = np.split(idx, np.where(np.diff(idx) > MAX_GAP)[0] + 1)
        for run in runs:
            if len(run) < 2:
                continue
            fr = run + lo
            tt = ts[fr]
            xs, ys = s.x[fr].copy(), s.y[fr].copy()
            if smooth > 0 and len(run) > 2 * smooth:
                k = 2 * smooth + 1
                ker = np.ones(k) / k
                xs = np.convolve(np.pad(xs, smooth, mode="reflect", reflect_type="odd"), ker, mode="valid")
                ys = np.convolve(np.pad(ys, smooth, mode="reflect", reflect_type="odd"), ker, mode="valid")
            vx, vy = np.gradient(xs, tt), np.gradient(ys, tt)
            F[run, 2], F[run, 3] = vx, vy
            F[run, 6], F[run, 7] = np.gradient(vx, tt), np.gradient(vy, tt)
    F *= P[:, None]
    return F.astype(np.float32), P.astype(np.float32)


# ----------------------------------------------------------------------------- yükleme
def segment_key(fname, prefix, ext):
    base = fname[:-len(ext)]
    return base[len(prefix):] if base.startswith(prefix) else base


def _pick(*paths):
    for p in paths:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(paths[-1])


def load_meta(meta_dir, seg):
    ts_path = _pick(os.path.join(meta_dir, "ts_info", f"{seg}.json"),
                    os.path.join(meta_dir, "ts_info", f"ts_{seg}.json"))
    ego_path = _pick(os.path.join(meta_dir, "ego_info", f"{seg}.npz"),
                     os.path.join(meta_dir, "ego_info", f"ego_{seg}.npz"))
    gt_path = _pick(os.path.join(meta_dir, "gt", f"{seg}.npz"),
                    os.path.join(meta_dir, "gt", f"gt_{seg}.npz"))
    ts = np.array(json.load(open(ts_path))) * 1e-6
    ego_z = np.load(ego_path, allow_pickle=True)
    if "matrix_names" in ego_z.files:
        names = [str(n) for n in ego_z["matrix_names"]]
    else:
        names = []
    k = next((i for i, n in enumerate(names) if "ego2global" in n), None)
    if k is None:
        k = next((i for i, n in enumerate(names) if "global" in n.lower()), 0)
        global _EGO_WARNED
        if not _EGO_WARNED:
            _EGO_WARNED = True
            print(f"UYARI: 'ego2global' bulunamadı; matris {k} kullanılıyor. "
                  f"npz anahtarları: {list(ego_z.files)} | matrix_names: {names[:8]}")
    mats = [np.asarray(ego_z["ego_infos"][f][0][k], dtype=np.float64) for f in range(len(ego_z["ego_infos"]))]
    gt_z = np.load(gt_path, allow_pickle=True)
    return ts, mats, gt_z["bboxes"], gt_z["ids"], gt_z["types"]


def load_tracks(tracks_dir, seg):
    out = {}
    for nt, cls in CLS_DIR.items():
        path = os.path.join(tracks_dir, cls, f"{cls}_{seg}.npz")
        if not os.path.isfile(path):
            path2 = os.path.join(tracks_dir, cls, f"{seg}.npz")
            path = path2 if os.path.isfile(path2) else None
        if path is None:
            out[nt] = None
            continue
        z = np.load(path, allow_pickle=True)
        out[nt] = (z["ids"], z["bboxes"])
    return out


# ----------------------------------------------------------------------------- segment işleme
def build_series_and_matches(ts, ego_mats, gt_bb, gt_ids, gt_tp, tracks, radius, min_score):
    T = len(ts)
    ego = Series(T)
    ego.present[:] = True
    for f, m in enumerate(ego_mats):
        ego.x[f], ego.y[f] = m[0, 3], m[1, 3]
        ego.yaw[f] = math.atan2(m[1, 0], m[0, 0])
    ego.kinematics(ts, backward=True)

    gt_series, gt_type = {}, {}
    gt_frame = [[] for _ in range(T)]                 # f -> [(gid, x, y)]
    for f in range(T):
        for k, gid in enumerate(list(gt_ids[f])):
            b = gt_bb[f][k]
            nt = WAYMO_TYPE_TO_NTYPE.get(int(gt_tp[f][k]))
            if nt is None or math.hypot(b[0] - ego.x[f], b[1] - ego.y[f]) > radius:
                continue
            s = gt_series.setdefault(gid, Series(T))
            gt_type[gid] = nt
            s.present[f] = True
            s.x[f], s.y[f], s.yaw[f] = b[0], b[1], wrap_angle(b[3])
            gt_frame[f].append((gid, b[0], b[1]))
    for s in gt_series.values():
        s.kinematics(ts)

    trk_series, trk_type = {}, {}
    trk_frame = [[] for _ in range(T)]                # f -> [(tkey, x, y)]
    for nt, data in tracks.items():
        if data is None:
            continue
        ids_a, bb_a = data
        Tt = min(T, len(ids_a))
        for f in range(Tt):
            for k, tid in enumerate(list(ids_a[f])):
                b = bb_a[f][k]
                if len(b) > 7 and b[7] < min_score:
                    continue
                if math.hypot(b[0] - ego.x[f], b[1] - ego.y[f]) > radius:
                    continue
                key = (nt, int(tid))
                s = trk_series.setdefault(key, Series(T))
                trk_type[key] = nt
                s.present[f] = True
                s.x[f], s.y[f] = b[0], b[1]
                s.yaw[f] = wrap_angle(b[3] + math.pi / 2)     # nuScenes -> Waymo heading
                trk_frame[f].append((key, b[0], b[1]))
    for s in trk_series.values():
        s.kinematics(ts, fix_heading=True)

    # frame bazlı açgözlü eşleştirme (sınıf içi, mesafe eşikli)
    match_gt = [dict() for _ in range(T)]             # f -> {gid: tkey}
    match_tr = [dict() for _ in range(T)]             # f -> {tkey: gid}
    for f in range(T):
        for nt in TARGET_NTYPES:
            gs = [(g, x, y) for (g, x, y) in gt_frame[f] if gt_type[g] == nt]
            trs = [(t, x, y) for (t, x, y) in trk_frame[f] if t[0] == nt]
            cands = []
            for g, gx, gy in gs:
                for t, tx, ty in trs:
                    d = math.hypot(gx - tx, gy - ty)
                    if d <= MATCH_THR[nt]:
                        cands.append((d, g, t))
            cands.sort(key=lambda c: c[0])
            for d, g, t in cands:
                if g not in match_gt[f] and t not in match_tr[f]:
                    match_gt[f][g] = t
                    match_tr[f][t] = g

    return ego, gt_series, gt_type, trk_series, trk_type, match_gt, match_tr


def composed_series(gid, gt_s, trk_series, match_gt, ts):
    """gtid: GT kimliği altinda, o frame'de eşleşen track'in konumları."""
    T = len(gt_s.present)
    s = Series(T)
    for f in range(T):
        tkey = match_gt[f].get(gid)
        if tkey is not None:
            tr = trk_series[tkey]
            s.present[f] = True
            s.x[f], s.y[f], s.yaw[f] = tr.x[f], tr.y[f], tr.yaw[f]
    s.kinematics(ts)
    return s


def coverage_stats(seg, T, gt_series, gt_type, trk_series, trk_type, match_gt, match_tr):
    rows = []
    for nt in TARGET_NTYPES:
        gt_obs = sum(int(s.present.sum()) for g, s in gt_series.items() if gt_type[g] == nt)
        trk_obs = sum(int(s.present.sum()) for t, s in trk_series.items() if trk_type[t] == nt)
        matched = sum(1 for f in range(T) for g in match_gt[f] if gt_type[g] == nt)
        # ID switch: bir track'in eşleştiği GT'nin değişmesi
        sw = 0
        for t, s in trk_series.items():
            if trk_type[t] != nt:
                continue
            last = None
            for f in np.flatnonzero(s.present):
                g = match_tr[f].get(t)
                if g is not None:
                    if last is not None and g != last:
                        sw += 1
                    last = g
        # fragment: bir GT'nin segment boyunca kaçla track'e bölündüğü - 1
        fr = 0
        for g, s in gt_series.items():
            if gt_type[g] != nt:
                continue
            tks = {match_gt[f][g] for f in np.flatnonzero(s.present) if g in match_gt[f]}
            fr += max(len(tks) - 1, 0)
        rows.append({"segment": seg, "class": CLS_DIR[nt], "frames": T,
                     "gt_obs": gt_obs, "matched_obs": matched,
                     "miss_rate": round(1 - matched / gt_obs, 4) if gt_obs else "",
                     "track_obs": trk_obs, "false_obs": trk_obs - matched,
                     "false_rate": round(1 - matched / trk_obs, 4) if trk_obs else "",
                     "unique_gt": sum(1 for g in gt_series if gt_type[g] == nt),
                     "unique_tracks": sum(1 for t in trk_series if trk_type[t] == nt),
                     "id_switches": sw, "fragments": fr})
    return rows


# ----------------------------------------------------------------------------- graf kurma
def build_graph(nodes, ego, t, t_obs, t_fut, ts):
    """nodes: [(ntype, int_id, obs_series, fut_series_or_None)]; t = referans frame."""
    by_type = {nt: [] for nt in TARGET_NTYPES}
    for nt, nid, so, sf in nodes:
        by_type[nt].append((nid, so, sf))
    if sum(len(v) for v in by_type.values()) == 0:
        return None

    counts = {EGO: 1}
    counts.update({nt: len(by_type[nt]) for nt in TARGET_NTYPES})
    g = dgl.heterograph({rel: complete_bipartite(counts[rel[0]], counts[rel[2]])
                         for rel in CANONICAL_ETYPES}, num_nodes_dict=counts)

    so_, sf_ = slice(t - t_obs + 1, t + 1), slice(t + 1, t + 1 + t_fut)

    def fill(nt, items):
        N = len(items)
        obs = np.zeros((N, t_obs, FEAT_NUM), dtype=np.float32)
        obs_m = np.zeros((N, t_obs), dtype=np.float32)
        fut = np.zeros((N, t_fut, 2), dtype=np.float32)
        fut_m = np.zeros((N, t_fut), dtype=np.float32)
        ids = np.zeros(N, dtype=np.int64)
        cur_xy = np.zeros((N, 2), dtype=np.float32)
        cur_yaw = np.zeros((N, 1), dtype=np.float32)
        feat = np.zeros((N, FEAT_NUM), dtype=np.float32)
        for j, (nid, so, sf) in enumerate(items):
            ids[j] = nid
            obs[j], obs_m[j] = window_obs(so, t, t_obs, ts)          # nedensel kinematik
            cur_xy[j] = so.XY[t]; cur_yaw[j] = so.yaw[t]; feat[j] = obs[j][-1]
            if sf is not None:
                fut[j] = sf.XY[sf_]; fut_m[j] = sf.P[sf_]
        g.nodes[nt].data["id"] = th.from_numpy(ids)
        g.nodes[nt].data["feat"] = th.from_numpy(feat)
        g.nodes[nt].data["obs"] = th.from_numpy(obs.reshape(N, t_obs * FEAT_NUM))
        g.nodes[nt].data["obs_mask"] = th.from_numpy(obs_m)
        g.nodes[nt].data["cur_xy"] = th.from_numpy(cur_xy)
        g.nodes[nt].data["cur_yaw"] = th.from_numpy(cur_yaw)
        g.nodes[nt].data["fut"] = th.from_numpy(fut.reshape(N, t_fut * 2))
        g.nodes[nt].data["fut_mask"] = th.from_numpy(fut_m)

    for nt in TARGET_NTYPES:
        fill(nt, by_type[nt])
    # ego
    g.nodes[EGO].data["id"] = th.zeros(1, dtype=th.int64)
    g.nodes[EGO].data["feat"] = th.from_numpy(ego.F[t:t + 1].copy())
    g.nodes[EGO].data["obs"] = th.from_numpy(ego.F[so_].reshape(1, -1).copy())
    g.nodes[EGO].data["obs_mask"] = th.from_numpy(ego.P[so_].reshape(1, -1).copy())
    g.nodes[EGO].data["cur_xy"] = th.from_numpy(ego.XY[t:t + 1].copy())
    g.nodes[EGO].data["cur_yaw"] = th.tensor([[ego.yaw[t]]], dtype=th.float32)
    g.nodes[EGO].data["fut"] = th.zeros(1, t_fut * 2)
    g.nodes[EGO].data["fut_mask"] = th.zeros(1, t_fut)
    return g


def majority_gt(tkey, match_tr, t, t_obs):
    votes = collections.Counter()
    for f in range(t - t_obs + 1, t + 1):
        g = match_tr[f].get(tkey)
        if g is not None:
            votes[g] += 1
    return votes.most_common(1)[0][0] if votes else None


def process_segment(seg, meta_dir, tracks_dir, out_dir, configs, radius, t_obs, t_fut, min_score, overwrite):
    done = all(os.path.isfile(os.path.join(out_dir, c, seg + ".bin")) for c in configs)
    if done and not overwrite:
        return seg, {c: -1 for c in configs}, []

    ts, ego_mats, gt_bb, gt_ids, gt_tp = load_meta(meta_dir, seg)
    tracks = load_tracks(tracks_dir, seg)
    if all(v is None for v in tracks.values()):
        return seg, None, []
    T = min(len(ts), len(ego_mats), len(gt_bb))      # iz dizisi kısa olan sınıfta eksik frame'ler boş sayılır
    short = {CLS_DIR[nt]: len(v[0]) for nt, v in tracks.items() if v is not None and len(v[0]) < T}
    if short:
        print(f"  uyarı {seg}: iz dizisi segmentten kısa {short} (T={T}); eksik frame'ler boş kabul edildi")
    ts = ts[:T]

    ego, gt_s, gt_t, trk_s, trk_t, m_gt, m_tr = build_series_and_matches(
        ts, ego_mats[:T], gt_bb, gt_ids, gt_tp, tracks, radius, min_score)

    gid2int = {g: i + 1 for i, g in enumerate(sorted(gt_s))}
    tk2int = {t: i + 1 for i, t in enumerate(sorted(trk_s))}
    comp_cache = {}

    counts = {}
    for cfg in configs:
        graphs, anchors = [], []
        for t in range(t_obs - 1, T - t_fut):
            nodes = []
            if cfg == "gt":
                for g, s in gt_s.items():
                    if s.present[t]:
                        nodes.append((gt_t[g], gid2int[g], s, s))
            elif cfg == "gtsel":
                for g in m_gt[t]:
                    nodes.append((gt_t[g], gid2int[g], gt_s[g], gt_s[g]))
            elif cfg == "gtid":
                for g in m_gt[t]:
                    if g not in comp_cache:
                        comp_cache[g] = composed_series(g, gt_s[g], trk_s, m_gt, ts)
                    nodes.append((gt_t[g], gid2int[g], comp_cache[g], gt_s[g]))
            elif cfg == "full":
                for tk, s in trk_s.items():
                    if s.present[t]:
                        # etiket YALNIZCA çapa anındaki eşleşmeden: eşleşmeyen iz grafta etkileşim
                        # düğümü olarak kalır, kayba/metriğe girmez (ID değişiminde yanlış etiket riski yok)
                        g = m_tr[t].get(tk)
                        nodes.append((trk_t[tk], tk2int[tk], s, gt_s.get(g) if g is not None else None))
            G = build_graph(nodes, ego, t, t_obs, t_fut, ts)
            if G is not None:
                graphs.append(G); anchors.append(t)
        os.makedirs(os.path.join(out_dir, cfg), exist_ok=True)
        if graphs:
            dgl.save_graphs(os.path.join(out_dir, cfg, seg + ".bin"), graphs,
                            {"anchor_frame": th.tensor(anchors, dtype=th.int64)})
        counts[cfg] = len(graphs)

    cov = coverage_stats(seg, T, gt_s, gt_t, trk_s, trk_t, m_gt, m_tr)
    # yön tanısı (nuScenes -> Waymo +pi/2 dönüşümünün doğrulanması): eşleşen çiftlerde |Δyaw| < 30°
    for r in cov:
        nt = next(k for k, v in CLS_DIR.items() if v == r["class"])
        n = ok = 0
        for f in range(T):
            for g, tk in m_gt[f].items():
                if gt_t[g] != nt:
                    continue
                d = abs(wrap_angle(trk_s[tk].yaw[f] - gt_s[g].yaw[f]))
                n += 1; ok += d < math.radians(30)
        r["yaw_pairs"], r["yaw_ok"] = n, ok
    return seg, counts, cov


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_dir", required=True, help="ts_info/, ego_info/, gt/ içeren klasör")
    ap.add_argument("--tracks_dir", required=True, help="vehicle/, pedestrian/, cyclist/ içeren klasör")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--configs", nargs="+", default=["gtsel", "gtid", "full"],
                    choices=["gt", "gtsel", "gtid", "full"])
    ap.add_argument("--radius", type=float, default=50.0)
    ap.add_argument("--t_obs", type=int, default=10)
    ap.add_argument("--t_fut", type=int, default=80)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--thr_vehicle", type=float, default=2.0)
    ap.add_argument("--thr_pedestrian", type=float, default=1.0)
    ap.add_argument("--thr_cyclist", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0, help="ilk N segment (hata ayıklama)")
    ap.add_argument("--smooth", type=int, default=2,
                    help="kinematik türev için konum yumuşatma yarı-penceresi (0 = kapalı; ham konum/etiket değişmez)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    MATCH_THR[VEH], MATCH_THR[PED], MATCH_THR[CYC] = args.thr_vehicle, args.thr_pedestrian, args.thr_cyclist
    global SMOOTH_HALF_WIN
    SMOOTH_HALF_WIN = args.smooth

    gt_dir = os.path.join(args.meta_dir, "gt")
    if not os.path.isdir(gt_dir):
        alt = [d for d in os.listdir(args.meta_dir)] if os.path.isdir(args.meta_dir) else []
        raise SystemExit(f"HATA: klasör yok: {gt_dir}\n  meta_dir içeriği: {alt}")
    files = sorted(os.listdir(gt_dir))
    segs = sorted(segment_key(f, "gt_", ".npz") for f in files if f.endswith(".npz"))
    if not segs:
        raise SystemExit(f"HATA: {gt_dir} içinde gt_*.npz bulunamadı.\n"
                         f"  klasördeki ilk dosyalar: {files[:5]}\n"
                         f"  (adlandırma farklıysa söyleyin, betik uyarlanır)")
    if args.limit:
        segs = segs[:args.limit]
    print(f"{len(segs)} segment | konfig: {args.configs} | eşikler: {MATCH_THR}")
    os.makedirs(args.output_dir, exist_ok=True)

    cov_rows, t0 = [], time.time()
    for i, seg in enumerate(segs, 1):
        try:
            seg, counts, cov = process_segment(seg, args.meta_dir, args.tracks_dir, args.output_dir,
                                               args.configs, args.radius, args.t_obs, args.t_fut,
                                               args.min_score, args.overwrite)
        except FileNotFoundError as e:
            print(f"[{i}/{len(segs)}] {seg}: eksik dosya atlandı ({e.filename})")
            continue
        if counts is None:
            print(f"[{i}/{len(segs)}] {seg}: track dosyası yok, atlandı")
            continue
        cov_rows.extend(cov)
        tag = ", ".join(f"{c}={'atlandı' if n < 0 else n}" for c, n in counts.items())
        print(f"[{i}/{len(segs)}] {seg}: {tag}")

    if cov_rows:
        import csv
        path = os.path.join(args.output_dir, "coverage.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
            w.writeheader(); w.writerows(cov_rows)
        print(f"\nkapsama -> {path}")
        agg = collections.defaultdict(lambda: collections.Counter())
        for r in cov_rows:
            for k in ["gt_obs", "matched_obs", "track_obs", "false_obs", "id_switches", "fragments", "yaw_pairs", "yaw_ok"]:
                agg[r["class"]][k] += r[k]
        for cls, c in agg.items():
            miss = 1 - c["matched_obs"] / c["gt_obs"] if c["gt_obs"] else 0
            fr = c["false_obs"] / c["track_obs"] if c["track_obs"] else 0
            print(f"  {cls:10s} kaçırma {miss:.1%} | yanlış-track {fr:.1%} | "
                  f"ID switch {c['id_switches']} | fragment {c['fragments']} | "
                  f"yön uyumu (|Δyaw|<30°) {c['yaw_ok'] / max(c['yaw_pairs'], 1):.1%}")
    print(f"toplam {time.time()-t0:.0f} sn")


if __name__ == "__main__":
    main()
