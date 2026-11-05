"""
train.py
--------
Üç zaman kodlayıcısını (gru / lstm / conv1d) AYNI ŞARTLARDA eş zamanlı eğitir:
  * aynı tohum, aynı batch sırası (her epoch yeniden karıştırılır, üç model aynı sırayı görür)
  * her batch önce gru, sonra lstm, sonra conv1d tarafından işlenir
  * iki model-seçim protokolü aynı koşuda raporlanır:
      A) 'heldout' : en iyi epoch, eğitimden ayrılan tutma kümesinde seçilir (--heldout_dir)
      B) 'val'     : en iyi epoch, tüm doğrulama kümesinde seçilir (literatürdeki yaygın uygulama)
    Her iki protokolde de raporlanan sayılar TÜM doğrulama kümesinden gelir.
  * --seeds ile birden çok tohum: ortalama ± std (summary_seeds.csv)
  * ablation bayrakları: --graph_mode shared (ortak ağırlık, ilişki bazlı toplama) | homo (tam homojen graf),
    --no_ego (ego kenarları kapalı),
    --fusion sum (kapı yok), --no_agent_frame (global koordinat), --require_full_future (eski ölçüt)
  * doğrulama kümesinde çıkarım süresi (ms / sahne) ölçülür

  python train.py --train_dir ./train --heldout_dir ./train_heldout --val_dir ./val \
                  --encoders gru lstm conv1d --t_fut 50 80 --seeds 0 1 2 --out_dir ./runs/gt

Çıktılar (out_dir/fut{T}/):
  seed{S}/{encoder}/log.csv, best_heldout.pth, best_val.pth
  seed{S}/summary.csv       her kodlayıcı × protokol için doğrulama metrikleri
  summary_seeds.csv         tohumlar üzerinden ortalama ± std
"""

import os
import csv
import time
import random
import argparse
import statistics

import numpy as np
import torch
import torch.nn as nn
import dgl
from torch.utils.data import DataLoader

from model import TrajectoryModel, TARGET_NTYPES

TYPE_NAMES = {'1': "vehicle", '2': "pedestrian", '4': "cyclist"}
METRIC_KEYS = ["ade_all", "fde_all", "ade_vehicle", "fde_vehicle", "ade_pedestrian", "fde_pedestrian",
               "ade_cyclist", "fde_cyclist", "ade_mean_types", "loss", "ms_per_scene"]

REQUIRE_FULL_FUTURE = False   # True: eski davranış — ufkun tamamında görünür olmayan ajan tamamen atılır


# ----------------------------------------------------------------------------- veri
def load_graph_dir(dir_path):
    graphs = []
    for f in sorted(os.listdir(dir_path)):
        if f.endswith(".bin"):
            gs, _ = dgl.load_graphs(os.path.join(dir_path, f))
            graphs.extend(gs)
    return graphs


def make_loader(graphs, batch_size, shuffle, seed=0):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle, collate_fn=dgl.batch,
                      drop_last=False, generator=gen if shuffle else None)


def targets(bg, nt, t_fut):
    N = bg.num_nodes(nt)
    gt = bg.nodes[nt].data["fut"][:, : 2 * t_fut].view(N, t_fut, 2)
    mask = bg.nodes[nt].data["fut_mask"][:, :t_fut]
    if REQUIRE_FULL_FUTURE:
        mask = mask * mask.all(dim=1, keepdim=True).float()   # eksik adımı olan ajanın tüm adımları 0
    return gt, mask


# ----------------------------------------------------------------------------- kayıp / metrik
def masked_loss(pred, gt, mask, kind="mse"):
    if kind == "mse":
        per = ((pred - gt) ** 2).sum(-1)
    elif kind == "huber":
        per = nn.functional.smooth_l1_loss(pred, gt, reduction="none", beta=1.0).sum(-1)
    else:
        per = (pred - gt).norm(dim=-1)
    return (per * mask).sum(), mask.sum()


class MetricAcc:
    def __init__(self):
        self.ade = {k: [0.0, 0.0] for k in ["all"] + TARGET_NTYPES}
        self.fde = {k: [0.0, 0.0] for k in ["all"] + TARGET_NTYPES}
        self.loss = [0.0, 0.0]
        self.time_s, self.scenes = 0.0, 0

    def add(self, nt, pred, gt, mask, loss_sum=0.0, loss_cnt=0.0):
        err = (pred - gt).norm(dim=-1)
        a_s, a_c = (err * mask).sum().item(), mask.sum().item()
        f_s, f_c = (err[:, -1] * mask[:, -1]).sum().item(), mask[:, -1].sum().item()
        for k in ("all", nt):
            self.ade[k][0] += a_s; self.ade[k][1] += a_c
            self.fde[k][0] += f_s; self.fde[k][1] += f_c
        self.loss[0] += loss_sum; self.loss[1] += loss_cnt

    def result(self):
        r = {}
        for k in ["all"] + TARGET_NTYPES:
            name = "all" if k == "all" else TYPE_NAMES[k]
            r[f"ade_{name}"] = self.ade[k][0] / max(self.ade[k][1], 1)
            r[f"fde_{name}"] = self.fde[k][0] / max(self.fde[k][1], 1)
        present = [TYPE_NAMES[k] for k in TARGET_NTYPES if self.ade[k][1] > 0]
        r["ade_mean_types"] = sum(r[f"ade_{n}"] for n in present) / max(len(present), 1)
        r["loss"] = self.loss[0] / max(self.loss[1], 1)
        r["ms_per_scene"] = 1000.0 * self.time_s / max(self.scenes, 1)
        return r


# ----------------------------------------------------------------------------- adımlar
def batch_loss(model, bg, t_fut, loss_kind, metrics):
    out = model(bg)
    loss_sum = torch.zeros((), device=bg.device)
    cnt_sum = torch.zeros((), device=bg.device)
    for nt, pred in out.items():
        gt, mask = targets(bg, nt, t_fut)
        ls, c = masked_loss(pred, gt, mask, loss_kind)
        loss_sum = loss_sum + ls
        cnt_sum = cnt_sum + c
        metrics.add(nt, pred.detach(), gt, mask, ls.item(), c.item())
    return loss_sum, cnt_sum


def train_epoch(models, optimizers, loader, device, t_fut, loss_kind, clip):
    """Tüm modeller aynı batch sırasını görür."""
    accs = {k: MetricAcc() for k in models}
    for m in models.values():
        m.train()
    for bg in loader:
        bg = bg.to(device)
        for k, model in models.items():                      # gru -> lstm -> conv1d, aynı batch
            loss_sum, cnt_sum = batch_loss(model, bg, t_fut, loss_kind, accs[k])
            if cnt_sum.item() == 0:
                continue
            optimizers[k].zero_grad(set_to_none=True)
            (loss_sum / cnt_sum).backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizers[k].step()
    return {k: a.result() for k, a in accs.items()}


@torch.no_grad()
def eval_epoch(models, loader, device, t_fut, loss_kind):
    accs = {k: MetricAcc() for k in models}
    for m in models.values():
        m.eval()
    cuda = device.type == "cuda"
    for bg in loader:
        bg = bg.to(device)
        n_scenes = bg.batch_size
        for k, model in models.items():
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(bg)                                  # yalnızca ileri geçiş zamanlanır
            if cuda:
                torch.cuda.synchronize()
            accs[k].time_s += time.perf_counter() - t0
            accs[k].scenes += n_scenes
            for nt, pred in out.items():
                gt, mask = targets(bg, nt, t_fut)
                ls, c = masked_loss(pred, gt, mask, loss_kind)
                accs[k].add(nt, pred, gt, mask, ls.item(), c.item())
    return {k: a.result() for k, a in accs.items()}


def fmt(r):
    return (f"ADE {r['ade_all']:.3f} FDE {r['fde_all']:.3f} | "
            f"veh {r['ade_vehicle']:.2f}/{r['fde_vehicle']:.2f} "
            f"ped {r['ade_pedestrian']:.2f}/{r['fde_pedestrian']:.2f} "
            f"cyc {r['ade_cyclist']:.2f}/{r['fde_cyclist']:.2f}")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); dgl.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- bir koşu (t_fut, tohum)
def run_experiment(args, t_fut, seed, train_graphs, val_loader, held_loader, device, run_dir):
    protocols = (["heldout"] if held_loader else []) + ["val"]
    os.makedirs(run_dir, exist_ok=True)
    train_loader = make_loader(train_graphs, args.batch_size, shuffle=True, seed=seed) if train_graphs else None

    models, optims, scheds, logs, best = {}, {}, {}, {}, {}
    for enc in args.encoders:
        set_seed(seed)                                       # her kodlayıcı aynı tohumla başlar
        models[enc] = TrajectoryModel(encoder=enc, d_model=args.d_model, n_heads=args.n_heads,
                                      dim_feedforward=args.dim_feedforward, dropout=args.dropout,
                                      t_obs=args.t_obs, t_fut=t_fut, aggregate=args.aggregate,
                                      fusion=args.fusion, n_tokens=args.n_tokens,
                                      agent_frame=not args.no_agent_frame,
                                      graph_mode=args.graph_mode, use_ego=not args.no_ego,
                                      type_embedding=args.type_embedding).to(device)
        optims[enc] = torch.optim.AdamW(models[enc].parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheds[enc] = torch.optim.lr_scheduler.ReduceLROnPlateau(optims[enc], mode="min", factor=0.5, patience=3)
        if args.init_from:
            ck = torch.load(args.init_from.format(encoder=enc), map_location=device)
            models[enc].load_state_dict(ck["model"])
            print(f"[init] {enc}: {args.init_from.format(encoder=enc)} (epoch {ck.get('epoch','?')})")
        os.makedirs(os.path.join(run_dir, enc), exist_ok=True)
        logs[enc] = os.path.join(run_dir, enc, "log.csv")
        best[enc] = {p: (float("inf"), -1, None) for p in protocols}
        n_params = sum(p.numel() for p in set(models[enc].parameters()))
        print(f"[fut{t_fut} seed{seed}] {enc}: {n_params/1e6:.2f} M parametre")

    if args.eval_only:
        va = eval_epoch(models, val_loader, device, t_fut, args.loss)
        he = eval_epoch(models, held_loader, device, t_fut, args.loss) if held_loader else None
        for enc in args.encoders:
            for proto in protocols:
                best[enc][proto] = (0.0, 0, dict(va[enc]))
            print(f"[eval_only] {enc:7s} | val {fmt(va[enc])}")
        rows = []
        with open(os.path.join(run_dir, "summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["encoder", "protocol", "seed", "selected_epoch"] + [f"val_{k}" for k in METRIC_KEYS])
            for enc in args.encoders:
                for proto in protocols:
                    _, ep, vm = best[enc][proto]
                    w.writerow([enc, proto, seed, ep] + [vm[k] for k in METRIC_KEYS])
                    rows.append((enc, proto, seed, ep, vm))
        return rows

    fields = None
    bad_epochs = 0
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_epoch(models, optims, train_loader, device, t_fut, args.loss, args.clip)
        va = eval_epoch(models, val_loader, device, t_fut, args.loss)
        he = eval_epoch(models, held_loader, device, t_fut, args.loss) if held_loader else None
        dt = time.time() - t0

        improved = False
        for enc in args.encoders:
            scheds[enc].step((he or va)[enc][args.select_metric])

            row = {"epoch": epoch, "lr": optims[enc].param_groups[0]["lr"], "time_s": round(dt, 1),
                   "train_loss": tr[enc]["loss"]}
            if he:
                row.update({f"heldout_{k}": v for k, v in he[enc].items()})
            row.update({f"val_{k}": v for k, v in va[enc].items()})
            if fields is None:
                fields = list(row.keys())
                for e2 in args.encoders:
                    with open(logs[e2], "w", newline="") as f:
                        csv.DictWriter(f, fieldnames=fields).writeheader()
            with open(logs[enc], "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)

            for proto in protocols:
                score = (he if proto == "heldout" else va)[enc][args.select_metric]
                if score < best[enc][proto][0]:
                    best[enc][proto] = (score, epoch, dict(va[enc]))
                    improved = True
                    torch.save({"model": models[enc].state_dict(), "args": vars(args), "encoder": enc,
                                "t_fut": t_fut, "seed": seed, "epoch": epoch, "protocol": proto,
                                "val": va[enc]}, os.path.join(run_dir, enc, f"best_{proto}.pth"))

            held_txt = f" | held {he[enc]['ade_all']:.3f}" if he else ""
            print(f"[fut{t_fut} s{seed}] ep {epoch:3d} {enc:7s} tr {tr[enc]['loss']:.3f}{held_txt} | val {fmt(va[enc])}")
        print(f"           epoch süresi {dt:.0f}s")

        bad_epochs = 0 if improved else bad_epochs + 1
        if args.patience > 0 and bad_epochs >= args.patience:
            print(f"early stopping: {args.patience} epoch boyunca hiçbir model iyileşmedi")
            break

    rows = []
    with open(os.path.join(run_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "protocol", "seed", "selected_epoch"] + [f"val_{k}" for k in METRIC_KEYS])
        print(f"\n=== fut{t_fut} seed{seed} özet (tüm doğrulama kümesi), {time.time()-t_all:.0f}s ===")
        for enc in args.encoders:
            for proto in protocols:
                _, ep, vm = best[enc][proto]
                w.writerow([enc, proto, seed, ep] + [vm[k] for k in METRIC_KEYS])
                rows.append((enc, proto, seed, ep, vm))
                print(f"{enc:7s} {proto:8s} ep {ep:3d} | {fmt(vm)} | {vm['ms_per_scene']:.1f} ms/sahne")
    return rows


def write_seed_summary(path, rows, encoders, protocols):
    """rows: (enc, proto, seed, epoch, metrics) -> ortalama ± std"""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        head = ["encoder", "protocol", "n_seeds"]
        for k in METRIC_KEYS:
            head += [f"{k}_mean", f"{k}_std"]
        w.writerow(head)
        print("\n=== tohumlar üzerinden ortalama ± std (tüm doğrulama kümesi) ===")
        for enc in encoders:
            for proto in protocols:
                sel = [r for r in rows if r[0] == enc and r[1] == proto]
                if not sel:
                    continue
                line = [enc, proto, len(sel)]
                txt = []
                for k in METRIC_KEYS:
                    vals = [r[4][k] for r in sel]
                    mean = statistics.mean(vals)
                    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
                    line += [mean, std]
                    if k in ("ade_all", "fde_all"):
                        txt.append(f"{k} {mean:.3f}±{std:.3f}")
                w.writerow(line)
                print(f"{enc:7s} {proto:8s} n={len(sel)} | " + " ".join(txt))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default=None, help="eğitim grafları (--eval_only ile gerekmez)")
    ap.add_argument("--val_dir", required=True, help="tüm doğrulama kümesi (raporlama)")
    ap.add_argument("--heldout_dir", default=None, help="eğitimden ayrılan tutma kümesi (protokol A seçimi)")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--encoders", nargs="+", default=["gru", "lstm", "conv1d"])
    ap.add_argument("--t_obs", type=int, default=10)
    ap.add_argument("--t_fut", type=int, nargs="+", default=[80])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--dim_feedforward", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n_tokens", type=int, default=8)
    ap.add_argument("--aggregate", default="mean", choices=["mean", "sum", "max"])
    ap.add_argument("--fusion", default="gate", choices=["gate", "sum"])
    ap.add_argument("--loss", default="mse", choices=["mse", "huber", "l2"])
    ap.add_argument("--select_metric", default="ade_all", choices=["ade_all", "ade_mean_types"])
    ap.add_argument("--no_agent_frame", action="store_true", help="ablation: ajan çerçevesi yok (global)")
    ap.add_argument("--graph_mode", default="hetero", choices=["hetero", "shared", "homo"],
                    help="hetero: tipe/ilişkiye özgü ağırlık | shared: ortak ağırlık + ilişki bazlı toplama | "
                         "homo: tam homojen graf (tek düğüm/kenar tipi)")
    ap.add_argument("--homogeneous", action="store_true", help="geriye uyumluluk: --graph_mode shared ile aynı")
    ap.add_argument("--type_embedding", action="store_true",
                    help="zaman kodlayıcı çıkışına tip başına öğrenilebilir vektör ekle (shared/homo ile kullanın)")
    ap.add_argument("--no_ego", action="store_true", help="ablation: ego kenarları kapalı")
    ap.add_argument("--require_full_future", action="store_true",
                    help="eski ölçüt: yalnızca ufkun tamamında görünür ajanlar kayıp ve metriklere girer")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--init_from", default=None,
                    help="başlangıç ağırlıkları (.pth); birden çok kodlayıcıda {encoder} yer tutucusu kullanılabilir, "
                         "ör. runs/gt_main/fut80/seed0/{encoder}/best_heldout.pth")
    ap.add_argument("--eval_only", action="store_true",
                    help="eğitme; --init_from ile yüklenen modeli val (ve heldout) üzerinde değerlendir")
    ap.add_argument("--patience", type=int, default=0,
                    help=">0 ise: hiçbir model hiçbir protokolde N epoch iyileşmezse dur (0 = sabit epoch)")
    args = ap.parse_args()

    global REQUIRE_FULL_FUTURE
    REQUIRE_FULL_FUTURE = args.require_full_future
    if args.homogeneous and args.graph_mode == "hetero":
        args.graph_mode = "shared"
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print("gelecek ölçütü:", "ufkun tamamı görünür ajanlar (eski)" if REQUIRE_FULL_FUTURE
          else "adım bazlı geçerlilik maskesi (Waymo standardı)")
    print("ablation:", {"graph_mode": args.graph_mode, "type_embedding": args.type_embedding,
                        "no_ego": args.no_ego, "fusion": args.fusion,
                        "agent_frame": not args.no_agent_frame})
    with open(os.path.join(args.out_dir, "config.txt"), "w") as f:
        f.write("\n".join(f"{k}={v}" for k, v in sorted(vars(args).items())))

    if not args.eval_only and not args.train_dir:
        ap.error("--train_dir gerekli (yalnızca --eval_only ile atlanabilir)")
    print("graflar yükleniyor...")
    train_graphs = load_graph_dir(args.train_dir) if args.train_dir else []
    val_graphs = load_graph_dir(args.val_dir)
    held_graphs = load_graph_dir(args.heldout_dir) if args.heldout_dir else None
    print(f"train {len(train_graphs)} | heldout {len(held_graphs) if held_graphs else 0} | val {len(val_graphs)}")
    protocols = (["heldout"] if held_graphs else []) + ["val"]

    val_loader = make_loader(val_graphs, args.batch_size, shuffle=False)
    held_loader = make_loader(held_graphs, args.batch_size, shuffle=False) if held_graphs else None

    for t_fut in args.t_fut:
        fut_dir = os.path.join(args.out_dir, f"fut{t_fut}")
        all_rows = []
        for seed in args.seeds:
            rows = run_experiment(args, t_fut, seed, train_graphs, val_loader, held_loader, device,
                                  os.path.join(fut_dir, f"seed{seed}"))
            all_rows.extend(rows)
        write_seed_summary(os.path.join(fut_dir, "summary_seeds.csv"), all_rows, args.encoders, protocols)


if __name__ == "__main__":
    main()
