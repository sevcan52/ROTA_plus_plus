"""
smoke_test.py
-------------
Waymo verisi olmadan tüm boru hattını sentetik graflarla dener:
  waymo_to_graphs.build_frame_graph / build_window  ->  dgl.batch  ->  TrajectoryModel ileri/geri  ->  train.run_epoch

  python smoke_test.py            # tüm kodlayıcılar, CPU
"""

import random
import torch
import dgl

from waymo_to_graphs import build_frame_graph, build_window, FEAT_NUM, TARGET_NTYPES, NTYPES, CANONICAL_ETYPES
from model import TrajectoryModel
from train import train_epoch, eval_epoch, make_loader

T_OBS, T_FUT = 10, 80
random.seed(0); torch.manual_seed(0)


def synthetic_segment(n_frames=T_OBS + T_FUT + 5, n_agents=(6, 3, 1), radius=50.0):
    """Sabit hızlı sentetik ajanlar; bazıları ara ara sahneden çıkar (eksik gözlem/etiket testi)."""
    agents = []
    aid = 1
    for nt, n in zip(TARGET_NTYPES, n_agents):
        for _ in range(n):
            x0, y0 = random.uniform(-30, 30), random.uniform(-30, 30)
            vx, vy = random.uniform(-8, 8), random.uniform(-8, 8)
            missing = set(random.sample(range(n_frames), k=random.randint(0, 20)))
            agents.append((aid, nt, x0, y0, vx, vy, missing)); aid += 1

    frames = []
    for t in range(n_frames):
        ego_feat = [t * 0.5, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ag = {nt: {'id': [], 'feat': []} for nt in TARGET_NTYPES}
        for (i, nt, x0, y0, vx, vy, missing) in agents:
            if t in missing:
                continue
            x, y = x0 + vx * 0.1 * t, y0 + vy * 0.1 * t
            h = torch.atan2(torch.tensor(vy), torch.tensor(vx)).item()
            ag[nt]['id'].append(i)
            ag[nt]['feat'].append([x, y, vx, vy, torch.cos(torch.tensor(h)).item(), torch.sin(torch.tensor(h)).item(), 0.0, 0.0])
        frames.append(build_frame_graph(ego_feat, ag))
    return frames


def main():
    # --- graflar
    graphs = []
    for seg in range(3):
        fr = synthetic_segment(n_agents=random.choice([(6, 3, 1), (4, 0, 0), (0, 5, 2)]))  # değişken yapı
        for t in range(T_OBS - 1, len(fr) - T_FUT):
            G = build_window(fr[t - T_OBS + 1: t + 1], fr[t + 1: t + 1 + T_FUT])
            if G is not None:
                graphs.append(G)
    print(f"{len(graphs)} pencere üretildi")
    g0 = graphs[0]
    assert set(g0.ntypes) == set(NTYPES) and len(g0.canonical_etypes) == len(CANONICAL_ETYPES)
    for nt in NTYPES:
        N = g0.num_nodes(nt)
        assert g0.nodes[nt].data['obs'].shape == (N, T_OBS * FEAT_NUM)
        assert g0.nodes[nt].data['fut_mask'].shape == (N, T_FUT)
    assert g0.nodes['0'].data['fut_mask'].sum() == 0, "ego için etiket olmamalı"
    assert g0.nodes['0'].data['obs_mask'].sum() == T_OBS

    # --- batch
    bg = dgl.batch(graphs[:8])
    print("batch:", {nt: bg.num_nodes(nt) for nt in NTYPES})

    # --- model
    for enc in ["gru", "lstm", "conv1d"]:
        for t_fut in [50, 80]:
            model = TrajectoryModel(encoder=enc, t_obs=T_OBS, t_fut=t_fut)
            out = model(bg)
            assert '0' not in out, "ego için tahmin üretilmemeli"
            for nt, p in out.items():
                assert p.shape == (bg.num_nodes(nt), t_fut, 2), (nt, p.shape)
            loss = sum(p.pow(2).mean() for p in out.values())
            loss.backward()
            n_grad = sum(1 for q in model.parameters() if q.grad is not None)
            print(f"{enc:7s} t_fut={t_fut}: ileri/geri OK, gradyanlı parametre tensörü {n_grad}")

    # --- ablation varyantları
    for kw in [dict(graph_mode="shared"), dict(graph_mode="homo"), dict(graph_mode="homo", use_ego=False),
               dict(graph_mode="homo", type_embedding=True),
               dict(homogeneous=True), dict(use_ego=False), dict(fusion="sum"), dict(agent_frame=False)]:
        m = TrajectoryModel(encoder="gru", t_obs=T_OBS, t_fut=80, **kw)
        out = m(bg)
        sum(p.pow(2).mean() for p in out.values()).backward()
        n_params = sum(p.numel() for p in set(m.parameters()))
        print(f"ablation {kw}: OK, {n_params/1e6:.2f} M parametre")

    # --- tam homojen: düğüm sırası doğru mu, ego değişmeden geçiyor mu, tek modül mü
    m = TrajectoryModel(encoder="gru", t_obs=T_OBS, t_fut=80, graph_mode="homo").eval()
    with torch.no_grad():
        x, _ = m._prepare_inputs(bg)
        h = m.temporal(x)
        hg, xh, sizes = m.interaction._to_homo(bg, h)
        assert hg.num_nodes() == sum(bg.num_nodes(nt) for nt in bg.ntypes)
        assert hg.num_edges() == sum(bg.num_edges(e) for e in bg.canonical_etypes)
        off = 0
        for nt, n in zip(bg.ntypes, sizes):              # sıra: g.ntypes, NTYPE kimliği ile tutarlı
            assert (hg.ndata[dgl.NTYPE][off:off + n] == bg.ntypes.index(nt)).all()
            off += n
        h1, h2 = m.interaction._forward_homo(bg, h)
        assert torch.allclose(h1['0'], h['0']) and torch.allclose(h2['0'], h['0']), "ego değişmemeli"
        assert isinstance(m.interaction.gat1, torch.nn.Module) and not hasattr(m.interaction.gat1, "mods")
    print("tam homojen: düğüm sırası, kenar sayısı, ego geçişi OK")

    # --- üç modeli aynı batch sırasıyla eğit / değerlendir
    models = {e: TrajectoryModel(encoder=e, t_obs=T_OBS, t_fut=80) for e in ["gru", "lstm", "conv1d"]}
    optims = {e: torch.optim.AdamW(m.parameters(), lr=1e-3) for e, m in models.items()}
    loader = make_loader(graphs, batch_size=8, shuffle=True, seed=0)
    tr = train_epoch(models, optims, loader, torch.device("cpu"), 80, "mse", 1.0)
    va = eval_epoch(models, loader, torch.device("cpu"), 80, "mse")
    for e in models:
        print(f"{e:7s} train ADE {tr[e]['ade_all']:.3f} | eval ADE {va[e]['ade_all']:.3f} "
              f"mean_types {va[e]['ade_mean_types']:.3f}")

    # --- karıştırma: epoch'lar arası farklı, aynı tohumla tekrar edilebilir
    order = lambda ld: [tuple(b.batch_num_nodes('1').tolist()) for b in ld]
    l1 = make_loader(graphs, batch_size=8, shuffle=True, seed=0)
    e1, e2 = order(l1), order(l1)
    assert e1 != e2, "epoch'lar arası karıştırma yok!"
    assert order(make_loader(graphs, batch_size=8, shuffle=True, seed=0)) == e1, "aynı tohum aynı sırayı vermeli"
    print("karıştırma: epoch'lar arası farklı, tohumla tekrarlanabilir OK")

    # --- kaydet / yükle
    dgl.save_graphs("/tmp/_smoke.bin", graphs[:4])
    gs, _ = dgl.load_graphs("/tmp/_smoke.bin")
    assert len(gs) == 4
    print("save/load OK — tüm testler geçti")


if __name__ == "__main__":
    main()
