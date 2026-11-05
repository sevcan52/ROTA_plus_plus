"""Fiziksel referans modeller: sabit hız (CV) ve sabit ivme (CA).
Eğitim gerektirmez; train.py ile AYNI graflar, AYNI adım-maskeli ADE/FDE tanımı ve sınıf ayrımıyla değerlendirir.
Tahmin: p^{t+k} = p^t + v^t (kΔt) [+ ½ a^t (kΔt)²], v^t ve a^t çapa anındaki özelliklerden (feat):
  - GT grafları: veri kümesindeki (etiketli) hız/ivme
  - algılama grafları (pipe_*): nedensel olarak konumdan türetilmiş hız/ivme
Kullanım:
  python cv_baseline.py --dirs data/val data/pipe_val/gt data/pipe_val/gtsel data/pipe_val/gtid data/pipe_val/full --t_fut 50 80
"""
import argparse, os, csv
import torch
from train import load_graph_dir
from model import TARGET_NTYPES

NAMES = {}
try:
    from train import TYPE_NAMES as NAMES
except Exception:
    pass
DT = 0.1

def evaluate(graphs, t_fut, mode):
    acc = {k: [0.0, 0.0, 0.0, 0.0] for k in ["all"] + list(TARGET_NTYPES)}   # ade_s, ade_c, fde_s, fde_c
    k = torch.arange(1, t_fut + 1, dtype=torch.float32).view(1, t_fut, 1) * DT
    for g in graphs:
        for nt in TARGET_NTYPES:
            N = g.num_nodes(nt)
            if N == 0:
                continue
            d = g.nodes[nt].data
            feat = d["feat"].float()
            p0 = d["cur_xy"].float().view(N, 1, 2)
            v = feat[:, 2:4].view(N, 1, 2)
            pred = p0 + v * k
            if mode == "ca":
                a = feat[:, 6:8].view(N, 1, 2)
                pred = pred + 0.5 * a * k ** 2
            gt = d["fut"][:, : 2 * t_fut].float().view(N, t_fut, 2)
            m = d["fut_mask"][:, :t_fut].float()
            err = (pred - gt).norm(dim=-1)
            for key in ("all", nt):
                acc[key][0] += (err * m).sum().item(); acc[key][1] += m.sum().item()
                acc[key][2] += (err[:, -1] * m[:, -1]).sum().item(); acc[key][3] += m[:, -1].sum().item()
    out = {}
    for key, (a_s, a_c, f_s, f_c) in acc.items():
        name = "all" if key == "all" else NAMES.get(key, str(key))
        out[f"ade_{name}"] = a_s / max(a_c, 1); out[f"fde_{name}"] = f_s / max(f_c, 1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--t_fut", type=int, nargs="+", default=[80])
    ap.add_argument("--out", default="cv_baseline.csv")
    a = ap.parse_args()
    rows = []
    for dpath in a.dirs:
        graphs = load_graph_dir(dpath)
        for tf in a.t_fut:
            for mode in ("cv", "ca"):
                r = evaluate(graphs, tf, mode)
                r.update(dir=dpath, t_fut=tf, model=mode)
                rows.append(r)
                cls = " | ".join(f"{n} {r.get('ade_'+n, float('nan')):.3f}/{r.get('fde_'+n, float('nan')):.3f}"
                                 for n in ("vehicle", "pedestrian", "cyclist"))
                print(f"{dpath:35s} {tf/10:.0f} s {mode.upper()}: ADE {r['ade_all']:.3f} FDE {r['fde_all']:.3f} | {cls}", flush=True)
    keys = ["dir", "t_fut", "model"] + [k for k in rows[0] if k not in ("dir", "t_fut", "model")]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("->", a.out)

if __name__ == "__main__":
    main()
