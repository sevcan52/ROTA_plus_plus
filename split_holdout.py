"""
split_holdout.py
----------------
Üretilmiş .bin graf dosyalarını (segment = dosya) model seçimi için tabakalı bir tutma kümesine ayırır.

Her dosya için sayılan: pencere sayısı, geçerli geleceği olan araç / yaya / bisikletli düğüm sayısı,
ve "yapı profili" (hangi tipler var: V, VP, VC, VPC ...). Seçim, tutma kümesindeki
tip oranlarını (özellikle yaya ve bisikletli) tüm kümeye yaklaştıracak şekilde açgözlü yapılır,
ve her yapı profilinden en az bir dosya alınmaya çalışılır.

  python split_holdout.py --src ./train --dst ./train_heldout --frac 0.1 --seed 0
  python split_holdout.py --src ./train --dst ./train_heldout --frac 0.1 --dry_run   # yalnızca rapor

Dosyalar taşınır (--copy ile kopyalanır). Hangi dosyaların ayrıldığı dst/holdout_files.txt'e yazılır.
"""

import os
import shutil
import random
import argparse
from collections import defaultdict

import torch
import dgl

TARGET = ['1', '2', '4']
NAME = {'1': 'V', '2': 'P', '4': 'C'}


def file_stats(path):
    gs, _ = dgl.load_graphs(path)
    cnt = {nt: 0 for nt in TARGET}
    profiles = set()
    for g in gs:
        present = []
        for nt in TARGET:
            n = int((g.nodes[nt].data['fut_mask'].sum(1) > 0).sum()) if g.num_nodes(nt) > 0 else 0
            cnt[nt] += n
            if n > 0:
                present.append(NAME[nt])
        profiles.add("".join(present) or "-")
    return {"windows": len(gs), "cnt": cnt, "profiles": profiles}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--frac", type=float, default=0.1, help="tutma kümesi oranı (pencere bazında)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="taşımak yerine kopyala")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed)

    files = sorted(f for f in os.listdir(args.src) if f.endswith(".bin"))
    stats = {f: file_stats(os.path.join(args.src, f)) for f in files}
    total_w = sum(s["windows"] for s in stats.values())
    total = {nt: sum(s["cnt"][nt] for s in stats.values()) for nt in TARGET}
    target_w = args.frac * total_w
    print(f"{len(files)} dosya, {total_w} pencere; düğümler V={total['1']} P={total['2']} C={total['4']}")

    # yapı profilleri
    by_profile = defaultdict(list)
    for f, s in stats.items():
        for p in s["profiles"]:
            by_profile[p].append(f)
    print("yapı profilleri (dosya sayısı):", {p: len(v) for p, v in sorted(by_profile.items())})

    # --- açgözlü tabakalı seçim
    chosen, cur_w = [], 0
    cur = {nt: 0 for nt in TARGET}
    remaining = set(files)

    def deficit_score(f):
        """Dosyayı ekleyince tip oranlarının hedef orandan sapmasını ne kadar azaltır (küçük = iyi)."""
        s = stats[f]
        score = 0.0
        for nt in TARGET:
            if total[nt] == 0:
                continue
            want = args.frac * total[nt]
            have = cur[nt] + s["cnt"][nt]
            w = 1.0 if nt == '1' else 4.0            # yaya/bisikletli dengesine daha çok ağırlık
            score += w * abs(have - want) / want
        return score

    # 1) her profilden en az bir dosya (nadir profiller önce)
    for p, fl in sorted(by_profile.items(), key=lambda kv: len(kv[1])):
        cand = [f for f in fl if f in remaining]
        if cand and not any(p in stats[f]["profiles"] for f in chosen):
            f = min(cand, key=deficit_score)
            chosen.append(f); remaining.discard(f); cur_w += stats[f]["windows"]
            for nt in TARGET:
                cur[nt] += stats[f]["cnt"][nt]

    # 2) hedef pencere sayısına kadar oranı en iyi düzelten dosyayı ekle
    while cur_w < target_w and remaining:
        f = min(remaining, key=deficit_score)
        chosen.append(f); remaining.discard(f); cur_w += stats[f]["windows"]
        for nt in TARGET:
            cur[nt] += stats[f]["cnt"][nt]

    print(f"\nTutma kümesi: {len(chosen)} dosya, {cur_w} pencere ({cur_w/total_w:.1%})")
    for nt in TARGET:
        share = cur[nt] / total[nt] if total[nt] else 0
        print(f"  {NAME[nt]}: {cur[nt]} / {total[nt]}  ({share:.1%}; hedef {args.frac:.1%})")
    cov = set().union(*(stats[f]["profiles"] for f in chosen))
    print("  kapsanan yapı profilleri:", sorted(cov), "| eksik:", sorted(set(by_profile) - cov))

    if args.dry_run:
        return
    os.makedirs(args.dst, exist_ok=True)
    for f in chosen:
        (shutil.copy2 if args.copy else shutil.move)(os.path.join(args.src, f), os.path.join(args.dst, f))
    with open(os.path.join(args.dst, "holdout_files.txt"), "w") as fh:
        fh.write("\n".join(chosen) + "\n")
    print(f"{'kopyalandı' if args.copy else 'taşındı'} -> {args.dst}")


if __name__ == "__main__":
    main()
