"""
waymo_to_graphs.py
------------------
Waymo Perception (tfrecord) -> DGL heterograf pencereleri.

Her pencere:
  * referans frame = t (şimdi); düğümler ve kenarlar bu frame'den
  * gözlem  : t-(T_OBS-1) ... t        (T_OBS frame, sonuncusu 'şimdi')
  * etiket  : t+1 ... t+T_FUT          (T_FUT frame)

Düğüm tipleri : '0' ego, '1' araç, '2' yaya, '4' bisikletli
İlişkiler     : her kaynak tipten (0,1,2,4) her hedef tipe (1,2,4) tam bağlı -> 12 ilişki
                ego yalnızca mesaj kaynağıdır; ego'ya gelen kenar yoktur, ego tahmin edilmez.
Tüm graflar aynı şemayla (boş tip/ilişki dahil) üretilir -> dgl.batch ile birleştirilebilir.

Düğüm verileri (her tip için):
  id        (N,)            int64   dosya içinde benzersiz ajan id'si (ego = 0)
  feat      (N, F)          float32 referans frame'deki özellikler (aşağıdaki FEATURES sırası)
  obs       (N, T_OBS*F)    float32 gözlem dizisi, satır-major (t, f)
  obs_mask  (N, T_OBS)      float32 1 = o frame'de gözlendi
  cur_xy    (N, 2)          float32 t anındaki global konum
  cur_yaw   (N, 1)          float32 t anındaki heading (rad)
  fut       (N, T_FUT*2)    float32 gelecek global (x, y) ; yalnızca hedef tiplerde anlamlı
  fut_mask  (N, T_FUT)      float32 1 = o frame'de gözlendi ; ego için hep 0

Kullanım:
  python waymo_to_graphs.py --input_dir /path/to/waymo/validation --output_dir ./data/val --workers 8
  python waymo_to_graphs.py --single /path/segment-xxx.tfrecord --output_dir ./debug
"""

import os
import math
import time
import argparse
import multiprocessing as mp

import numpy as np
import torch as th
import dgl

# ----------------------------------------------------------------------------- şema
EGO, VEH, PED, CYC = '0', '1', '2', '4'
NTYPES = [EGO, VEH, PED, CYC]
TARGET_NTYPES = [VEH, PED, CYC]
WAYMO_TYPE_TO_NTYPE = {1: VEH, 2: PED, 4: CYC}          # 3 = tabela, kullanılmıyor

# ('0','e01','1') ... ('4','e44','4')  -> 12 ilişki
CANONICAL_ETYPES = [(s, f"e{s}{d}", d) for s in NTYPES for d in TARGET_NTYPES]

FEATURES = ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h', 'ax', 'ay']
FEAT_NUM = len(FEATURES)

DEFAULT_T_OBS = 10
DEFAULT_T_FUT = 80
DEFAULT_RADIUS = 50.0

# Waymo laser_label.metadata.speed_x/y ve accel_x/y GLOBAL çerçevededir
# (proto'da belirtilmez; bakımcı açıklaması: github issue #55). Box center ve heading ise
# araç (ego) çerçevesindedir ve frame.pose ile global'e çevrilir.
# True yapılırsa hız/ivme ego yaw'ı ile döndürülür (yalnızca kendi verinizde kontrol edip
# araç çerçevesinde olduğunu doğrularsanız).
SPEED_IN_VEHICLE_FRAME = False


# ----------------------------------------------------------------------------- yardımcılar
def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def rotate(vx, vy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx - s * vy, s * vx + c * vy


def complete_bipartite(n_src, n_dst):
    """Tam bağlı (aynı tipte self-loop dahil) kenar listesi."""
    if n_src == 0 or n_dst == 0:
        e = th.zeros(0, dtype=th.int64)
        return e, e.clone()
    src = th.arange(n_src, dtype=th.int64).repeat(n_dst)
    dst = th.arange(n_dst, dtype=th.int64).repeat_interleave(n_src)
    return src, dst


# ----------------------------------------------------------------------------- ego
def ego_states(frames):
    """
    Tüm frame'ler için ego özellikleri (T, FEAT_NUM) ve ham poz (T, 4) = [x, y, yaw, t_sn].
    Hız/ivme ardışık pozlardan sonlu farkla.
    """
    raw = np.array([[f.pose.transform[3],
                     f.pose.transform[7],
                     math.atan2(f.pose.transform[4], f.pose.transform[0]),
                     f.timestamp_micros * 1e-6] for f in frames], dtype=np.float64)
    T = len(raw)
    vel = np.zeros((T, 2))
    acc = np.zeros((T, 2))
    for i in range(1, T):
        dt = max(raw[i, 3] - raw[i - 1, 3], 1e-3)
        vel[i] = (raw[i, :2] - raw[i - 1, :2]) / dt
    if T > 1:
        vel[0] = vel[1]
    for i in range(1, T):
        dt = max(raw[i, 3] - raw[i - 1, 3], 1e-3)
        acc[i] = (vel[i] - vel[i - 1]) / dt
    if T > 2:
        acc[1] = acc[2]
    if T > 1:
        acc[0] = acc[1]

    feats = np.zeros((T, FEAT_NUM), dtype=np.float32)
    feats[:, 0:2] = raw[:, 0:2]
    feats[:, 2:4] = vel
    feats[:, 4] = np.cos(raw[:, 2])
    feats[:, 5] = np.sin(raw[:, 2])
    feats[:, 6:8] = acc
    return feats, raw


# ----------------------------------------------------------------------------- ajanlar
def frame_agents(frame, ego_x, ego_y, ego_yaw, id_map, radius):
    """Bir frame'deki, ego'ya `radius` m içindeki ajanlar: {ntype: {'id': [...], 'feat': [...]}}"""
    pose = np.array(frame.pose.transform, dtype=np.float64).reshape(4, 4)
    out = {nt: {'id': [], 'feat': []} for nt in TARGET_NTYPES}

    for lab in frame.laser_labels:
        nt = WAYMO_TYPE_TO_NTYPE.get(lab.type)
        if nt is None:
            continue
        c = pose @ np.array([lab.box.center_x, lab.box.center_y, lab.box.center_z, 1.0])
        if math.hypot(c[0] - ego_x, c[1] - ego_y) > radius:
            continue

        vx, vy = lab.metadata.speed_x, lab.metadata.speed_y
        ax, ay = lab.metadata.accel_x, lab.metadata.accel_y
        if SPEED_IN_VEHICLE_FRAME:
            vx, vy = rotate(vx, vy, ego_yaw)
            ax, ay = rotate(ax, ay, ego_yaw)
        h = wrap_angle(lab.box.heading + ego_yaw)

        if lab.id not in id_map:
            id_map[lab.id] = len(id_map) + 1          # 0 ego'ya ayrılmıştır
        out[nt]['id'].append(id_map[lab.id])
        out[nt]['feat'].append([c[0], c[1], vx, vy, math.cos(h), math.sin(h), ax, ay])
    return out


# ----------------------------------------------------------------------------- frame grafı
def build_frame_graph(ego_feat, agents):
    """Tam şemalı (12 ilişki, 4 tip) heterograf; olmayan tipler 0 düğümlü."""
    counts = {EGO: 1}
    for nt in TARGET_NTYPES:
        counts[nt] = len(agents[nt]['id'])

    edges = {rel: complete_bipartite(counts[rel[0]], counts[rel[2]]) for rel in CANONICAL_ETYPES}
    g = dgl.heterograph(edges, num_nodes_dict=counts)

    g.nodes[EGO].data['id'] = th.zeros(1, dtype=th.int64)
    g.nodes[EGO].data['feat'] = th.as_tensor(ego_feat, dtype=th.float32).view(1, FEAT_NUM)
    for nt in TARGET_NTYPES:
        n = counts[nt]
        g.nodes[nt].data['id'] = th.tensor(agents[nt]['id'], dtype=th.int64).view(n)
        g.nodes[nt].data['feat'] = th.tensor(agents[nt]['feat'], dtype=th.float32).view(n, FEAT_NUM)
    return g


# ----------------------------------------------------------------------------- pencere
def build_window(obs_list, fut_list):
    """
    obs_list: T_OBS frame grafı [t-T_OBS+1 ... t]   (sonuncusu referans)
    fut_list: T_FUT frame grafı [t+1 ... t+T_FUT]
    Hedef tiplerde hiç düğüm yoksa None döner.
    """
    T_obs, T_fut = len(obs_list), len(fut_list)
    G = obs_list[-1].clone()

    if sum(G.num_nodes(nt) for nt in TARGET_NTYPES) == 0:
        return None

    for nt in NTYPES:
        N = G.num_nodes(nt)
        obs = th.zeros(N, T_obs, FEAT_NUM)
        obs_m = th.zeros(N, T_obs)
        fut = th.zeros(N, T_fut, 2)
        fut_m = th.zeros(N, T_fut)

        if N > 0:
            pos = {int(i): k for k, i in enumerate(G.nodes[nt].data['id'].tolist())}

            for t, g in enumerate(obs_list):
                if g.num_nodes(nt) == 0:
                    continue
                ids = g.nodes[nt].data['id'].tolist()
                feat = g.nodes[nt].data['feat']
                for k, i in enumerate(ids):
                    j = pos.get(int(i))
                    if j is not None:
                        obs[j, t] = feat[k]
                        obs_m[j, t] = 1.0

            if nt != EGO:                                   # ego için gelecek etiketi yok
                for t, g in enumerate(fut_list):
                    if g.num_nodes(nt) == 0:
                        continue
                    ids = g.nodes[nt].data['id'].tolist()
                    feat = g.nodes[nt].data['feat']
                    for k, i in enumerate(ids):
                        j = pos.get(int(i))
                        if j is not None:
                            fut[j, t] = feat[k, 0:2]
                            fut_m[j, t] = 1.0

        cur = G.nodes[nt].data['feat'] if N > 0 else th.zeros(0, FEAT_NUM)
        G.nodes[nt].data['obs'] = obs.reshape(N, T_obs * FEAT_NUM)
        G.nodes[nt].data['obs_mask'] = obs_m
        G.nodes[nt].data['cur_xy'] = cur[:, 0:2].clone()
        G.nodes[nt].data['cur_yaw'] = th.atan2(cur[:, 5], cur[:, 4]).view(N, 1)
        G.nodes[nt].data['fut'] = fut.reshape(N, T_fut * 2)
        G.nodes[nt].data['fut_mask'] = fut_m
    return G


def windows_from_frames(frame_graphs, t_obs, t_fut):
    graphs, anchors = [], []
    for t in range(t_obs - 1, len(frame_graphs) - t_fut):
        obs_list = frame_graphs[t - t_obs + 1: t + 1]
        fut_list = frame_graphs[t + 1: t + 1 + t_fut]
        G = build_window(obs_list, fut_list)
        if G is not None:
            graphs.append(G)
            anchors.append(t)
    return graphs, anchors


# ----------------------------------------------------------------------------- dosya
def process_file(job):
    path, out_dir, radius, t_obs, t_fut, overwrite = job
    out_path = os.path.join(out_dir, os.path.basename(path) + ".bin")
    if os.path.exists(out_path) and not overwrite:
        return path, -1, 0.0

    # TF yalnızca okuma için; GPU'ya dokunmasın
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from waymo_open_dataset import dataset_pb2 as open_dataset

    t0 = time.time()
    frames = []
    for rec in tf.data.TFRecordDataset(path, compression_type=''):
        f = open_dataset.Frame()
        f.ParseFromString(bytearray(rec.numpy()))
        frames.append(f)

    if len(frames) < t_obs + t_fut:
        return path, 0, time.time() - t0

    ego_feats, ego_raw = ego_states(frames)
    id_map = {}
    frame_graphs = []
    for i, f in enumerate(frames):
        agents = frame_agents(f, ego_raw[i, 0], ego_raw[i, 1], ego_raw[i, 2], id_map, radius)
        frame_graphs.append(build_frame_graph(ego_feats[i], agents))

    graphs, anchors = windows_from_frames(frame_graphs, t_obs, t_fut)
    if graphs:
        os.makedirs(out_dir, exist_ok=True)
        dgl.save_graphs(out_path, graphs, {"anchor_frame": th.tensor(anchors, dtype=th.int64)})
    return path, len(graphs), time.time() - t0


def load_graph_dir(dir_path):
    """Eğitim betiği için: bir klasördeki tüm .bin dosyalarını tek listede döndürür."""
    out = []
    for f in sorted(os.listdir(dir_path)):
        if f.endswith(".bin"):
            gs, _ = dgl.load_graphs(os.path.join(dir_path, f))
            out.extend(gs)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", help="tfrecord klasörü")
    ap.add_argument("--single", help="tek bir tfrecord dosyası (hata ayıklama)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    ap.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    ap.add_argument("--t_obs", type=int, default=DEFAULT_T_OBS)
    ap.add_argument("--t_fut", type=int, default=DEFAULT_T_FUT)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.single:
        files = [os.path.abspath(os.path.expanduser(args.single))]
    elif args.input_dir:
        in_dir = os.path.abspath(os.path.expanduser(args.input_dir))
        if not os.path.isdir(in_dir):
            ap.error(f"klasör yok: {in_dir}")
        files = sorted(os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.endswith(".tfrecord"))
        if not files:
            ap.error(f"klasörde .tfrecord dosyası yok: {in_dir}  (içerik: {os.listdir(in_dir)[:5]})")
    else:
        ap.error("--input_dir veya --single gerekli")

    for f in files:
        if not os.path.isfile(f):
            parent = os.path.dirname(f)
            print(f"HATA: dosya bulunamadı: {f}")
            if os.path.isdir(parent):
                print(f"  üst klasör var; içindeki ilk dosyalar: {sorted(os.listdir(parent))[:3]}")
            else:
                print(f"  üst klasör de yok: {parent}")
            raise SystemExit(1)

    jobs = [(f, args.output_dir, args.radius, args.t_obs, args.t_fut, args.overwrite) for f in files]
    print(f"{len(jobs)} dosya, {args.workers} işçi, şema: {len(NTYPES)} tip / {len(CANONICAL_ETYPES)} ilişki, F={FEAT_NUM}")

    t_start = time.time()
    total = 0
    if args.workers <= 1 or len(jobs) == 1:
        results = map(process_file, jobs)
    else:
        pool = mp.get_context("spawn").Pool(args.workers)
        results = pool.imap_unordered(process_file, jobs)

    for k, (path, n, dt) in enumerate(results, 1):
        tag = "atlandı (mevcut)" if n < 0 else f"{n} pencere"
        print(f"[{k}/{len(jobs)}] {os.path.basename(path)}: {tag}, {dt:.1f} sn")
        total += max(n, 0)

    if args.workers > 1 and len(jobs) > 1:
        pool.close()
        pool.join()
    print(f"Toplam {total} pencere, {time.time() - t_start:.1f} sn")


if __name__ == "__main__":
    main()
