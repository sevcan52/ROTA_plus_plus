"""
merge_seeds.py
--------------
Ayrı ayrı (ya da yarıda kalıp yeniden başlatılmış) tohum koşularının seed{S}/summary.csv dosyalarını
birleştirip train.py ile aynı biçimde summary_seeds.csv (ortalama ± std) üretir.

  python merge_seeds.py runs/abl_homo/fut80                  # klasördeki tüm seed*/summary.csv
  python merge_seeds.py runs/abl_homo/fut80 --seeds 0 1 2    # yalnızca bu tohumlar
  python merge_seeds.py --files a.csv b.csv c.csv --out summary_seeds.csv
"""

import os
import csv
import glob
import argparse
import statistics

METRIC_KEYS = ["ade_all", "fde_all", "ade_vehicle", "fde_vehicle", "ade_pedestrian", "fde_pedestrian",
               "ade_cyclist", "fde_cyclist", "ade_mean_types", "loss", "ms_per_scene"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fut_dir", nargs="?", help="ör. runs/abl_homo/fut80")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--files", nargs="+", default=None, help="summary.csv dosyalarını doğrudan ver")
    ap.add_argument("--out", default=None, help="varsayılan: <fut_dir>/summary_seeds.csv")
    args = ap.parse_args()

    if args.files:
        files = args.files
    elif args.fut_dir:
        files = sorted(glob.glob(os.path.join(args.fut_dir, "seed*", "summary.csv")))
    else:
        ap.error("fut_dir ya da --files gerekli")
    out = args.out or os.path.join(args.fut_dir or ".", "summary_seeds.csv")

    rows = []
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if args.seeds is None or int(r["seed"]) in args.seeds:
                    rows.append(r)
    if not rows:
        raise SystemExit("hiç satır bulunamadı")

    keys = []
    for r in rows:
        k = (r["encoder"], r["protocol"])
        if k not in keys:
            keys.append(k)

    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["encoder", "protocol", "n_seeds"]
        for k in METRIC_KEYS:
            head += [f"{k}_mean", f"{k}_std"]
        w.writerow(head)
        for enc, proto in keys:
            sel = [r for r in rows if r["encoder"] == enc and r["protocol"] == proto]
            seeds = sorted(int(r["seed"]) for r in sel)
            if len(set(seeds)) != len(seeds):
                raise SystemExit(f"{enc}/{proto}: aynı tohum birden fazla kez var: {seeds}")
            line = [enc, proto, len(sel)]
            txt = []
            for k in METRIC_KEYS:
                vals = [float(r[f"val_{k}"]) for r in sel]
                mean = statistics.mean(vals)
                std = statistics.stdev(vals) if len(vals) > 1 else 0.0
                line += [mean, std]
                if k in ("ade_all", "fde_all"):
                    txt.append(f"{k} {mean:.3f}±{std:.3f}")
            w.writerow(line)
            print(f"{enc:7s} {proto:8s} tohumlar {seeds} | " + " ".join(txt))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
