"""
model.py
--------
Heterojen graf + zaman kodlayıcı + özellik dikkati + kapılı tahmin başlığı.

Girdi : waymo_to_graphs.py ile üretilen (ve dgl.batch ile birleştirilebilen) heterograf
        düğüm verileri: obs (N, T_OBS*8), obs_mask (N, T_OBS), cur_xy (N, 2), cur_yaw (N, 1)
Çıktı : {ntype: (N, T_FUT, 2)}  -> yalnızca hedef tipler ('1','2','4'); ego ('0') için tahmin üretilmez.
        Değerler GLOBAL mutlak (x, y) konumlardır (cur_xy + ajan çerçevesindeki kümülatif yer değiştirme).

Akış:
  obs --(ajan çerçevesine çevir + mask kanalı)--> TemporalEncoder(gru|lstm|conv1d) --> h (N, d)
  h --> GraphInteractionLayer (GCN dalı + GATv2 dalı, kapılı birleştirme) --> h
  h --> FeatureAttentionLayer (düğüm içi özellik token'ları üzerinde self-attention) --> h
  h --> GatedPredictionHead (özellik kapısı + saf Linear) --> yer değiştirme --> global yörünge
"""

import torch
import torch.nn as nn
import dgl
from dgl.nn.pytorch import GraphConv, GATv2Conv

from hetero_layers import HeteroGraphConv, HeteroNodeApply

EGO, VEH, PED, CYC = '0', '1', '2', '4'
NTYPES = [EGO, VEH, PED, CYC]
TARGET_NTYPES = [VEH, PED, CYC]
CANONICAL_ETYPES = [(s, f"e{s}{d}", d) for s in NTYPES for d in TARGET_NTYPES]
FEAT_NUM = 8            # x, y, vx, vy, cos_h, sin_h, ax, ay
IN_CH = FEAT_NUM + 1    # + obs_mask kanalı


# ----------------------------------------------------------------------------- zaman kodlayıcı
class TemporalEncoder(nn.Module):
    def __init__(self, kind, in_ch, d_model, t_obs, num_layers=2, dropout=0.1):
        super().__init__()
        self.kind = kind
        rnn_drop = dropout if num_layers > 1 else 0.0
        if kind == "gru":
            self.net = nn.GRU(in_ch, d_model, num_layers, batch_first=True, dropout=rnn_drop)
        elif kind == "lstm":
            self.net = nn.LSTM(in_ch, d_model, num_layers, batch_first=True, dropout=rnn_drop)
        elif kind == "conv1d":
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, d_model, 3, padding=1), nn.LeakyReLU(),
                nn.Conv1d(d_model, d_model, 3, padding=1), nn.LeakyReLU(),
                nn.Flatten(),
                nn.Linear(d_model * t_obs, d_model), nn.LeakyReLU())
        else:
            raise ValueError(f"bilinmeyen kodlayıcı: {kind}")
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):                      # x: (N, T, C)
        if self.kind == "conv1d":
            h = self.net(x.transpose(1, 2))
        else:
            out, _ = self.net(x)
            h = out[:, -1, :]                  # son adım = 'şimdi', her zaman geçerli
        return self.norm(h)


# ----------------------------------------------------------------------------- graf etkileşimi
class GraphInteractionLayer(nn.Module):
    """
    İki dal:
      GCN dalı : hedef tip başına GraphConv (tip-duyarsız komşu ortalaması)
      GAT dalı : ilişki başına GATv2 (tip-duyarlı dikkat)
    Birleştirme: 'gate' (öğrenilen düğüm başına ağırlık) ya da 'sum'. Ardından rezidüel + LayerNorm.
    Ego mesaj almaz; h['0'] değişmeden geçer.
    """
    def __init__(self, d_model, n_heads, dropout, aggregate="mean", fusion="gate",
                 graph_mode="hetero", use_ego=True):
        """
        graph_mode : 'hetero' -> tipe/ilişkiye özgü ağırlıklar, ilişki bazlı toplama (tam heterojen)
                     'shared' -> ağırlıklar ortak, ama mesajlar hâlâ ilişki bazında toplanıp ortalanır
                                 (tipe özgü parametreler yok, tip-farkında toplama var)
                     'homo'   -> TAM HOMOJEN: graf tek düğüm / tek kenar tipine indirgenir,
                                 tüm komşular tek GraphConv / tek GATv2 softmax'ında birlikte toplanır
        use_ego    : False -> ego'dan çıkan kenarlar işlenmez (ego kenarı ablation'ı)
        """
        super().__init__()
        assert graph_mode in ("hetero", "shared", "homo")
        self.fusion = fusion
        self.graph_mode = graph_mode
        self.use_ego = use_ego
        shared = graph_mode != "hetero"
        skip = () if use_ego else (EGO,)
        etypes = [e for s, e, _ in CANONICAL_ETYPES if use_ego or s != EGO]

        def shared_or_per(keys, make):
            if shared:
                m = make()
                return {k: m for k in keys}
            return {k: make() for k in keys}

        if graph_mode == "homo":
            mk_gcn = lambda: GraphConv(d_model, d_model, norm="both", activation=nn.LeakyReLU(),
                                       allow_zero_in_degree=True)
            mk_gat = lambda: GATv2Conv(d_model, d_model, n_heads, feat_drop=dropout, attn_drop=dropout,
                                       residual=True, activation=nn.LeakyReLU(), allow_zero_in_degree=True)
            self.gcn1, self.gcn2 = mk_gcn(), mk_gcn()
            self.gat1, self.gat2 = mk_gat(), mk_gat()
            if fusion == "gate":
                self.gate = HeteroNodeApply(shared_or_per(TARGET_NTYPES, lambda: nn.Linear(2 * d_model, 2)))
            self.norm = HeteroNodeApply(shared_or_per(NTYPES, lambda: nn.LayerNorm(d_model)))
            self.last_gate = {}
            return

        def gcn():
            return HeteroGraphConv(shared_or_per(TARGET_NTYPES, lambda: GraphConv(
                d_model, d_model, norm="both", activation=nn.LeakyReLU())),
                key="dsttype", aggregate=aggregate, skip_src_types=skip)

        def gat():
            return HeteroGraphConv(shared_or_per(etypes, lambda: GATv2Conv(
                d_model, d_model, n_heads, feat_drop=dropout, attn_drop=dropout, residual=True,
                activation=nn.LeakyReLU(), allow_zero_in_degree=True)),
                key="etype", aggregate=aggregate, head_reduce="mean", skip_src_types=skip)

        self.gcn1, self.gcn2 = gcn(), gcn()
        self.gat1, self.gat2 = gat(), gat()
        if fusion == "gate":
            self.gate = HeteroNodeApply(shared_or_per(TARGET_NTYPES, lambda: nn.Linear(2 * d_model, 2)))
        self.norm = HeteroNodeApply(shared_or_per(NTYPES, lambda: nn.LayerNorm(d_model)))
        self.last_gate = {}

    # ---- tam homojen yol
    def _to_homo(self, g, h):
        """Heterografı tek tipli grafa çevirir; düğüm sırası g.ntypes sırasıdır."""
        hg = dgl.to_homogeneous(g)                     # ndata[dgl.NTYPE], edata[dgl.ETYPE] içerir
        if not self.use_ego:
            ego_eids = [i for i, (s, _, _) in enumerate(g.canonical_etypes) if s == EGO]
            et = hg.edata[dgl.ETYPE]
            drop = torch.isin(et, torch.tensor(ego_eids, device=et.device)).nonzero(as_tuple=True)[0]
            if drop.numel() > 0:
                hg = dgl.remove_edges(hg, drop)
        sizes = [g.num_nodes(nt) for nt in g.ntypes]
        d = next(iter(h.values())).shape[1]
        ref = next(iter(h.values()))
        x = torch.cat([h[nt] if nt in h else ref.new_zeros(0, d) for nt in g.ntypes], 0)
        return hg, x, sizes

    @staticmethod
    def _homo_conv(conv, hg, x):
        y = conv(hg, x)
        if y.dim() == 3:                               # GAT: (N, H, d) -> başlık ortalaması
            y = y.mean(1)
        no_in = (hg.in_degrees() == 0).unsqueeze(1)    # mesaj almayan düğüm (ego) değişmeden geçer,
        return torch.where(no_in, x, y)                # heterojen yoldaki davranışla aynı

    def _forward_homo(self, g, h):
        hg, x, sizes = self._to_homo(g, h)
        y1 = self._homo_conv(self.gcn2, hg, self._homo_conv(self.gcn1, hg, x))
        y2 = self._homo_conv(self.gat2, hg, self._homo_conv(self.gat1, hg, x))
        h1, h2 = {}, {}
        for nt, a, b in zip(g.ntypes, torch.split(y1, sizes), torch.split(y2, sizes)):
            if nt in h:
                h1[nt], h2[nt] = a, b
        return h1, h2

    def forward(self, g, h):
        if self.graph_mode == "homo":
            h1, h2 = self._forward_homo(g, h)
        else:
            h1 = self.gcn2(g, self.gcn1(g, h))
            h2 = self.gat2(g, self.gat1(g, h))
        out = {}
        for nt, x in h.items():
            if nt not in TARGET_NTYPES:
                out[nt] = x                                # ego: değişmez
                continue
            if self.fusion == "gate":
                w = torch.softmax(self.gate.mods[nt](torch.cat([h1[nt], h2[nt]], -1)), -1)
                self.last_gate[nt] = w.detach()
                fused = w[:, :1] * h1[nt] + w[:, 1:] * h2[nt]
            else:
                fused = h1[nt] + h2[nt]
            out[nt] = x + fused                            # rezidüel
        return self.norm(out)


# ----------------------------------------------------------------------------- özellik dikkati
class FeatureTokenAttention(nn.Module):
    """(N, d) -> (N, d): her düğümün kendi özellik haritası üzerinde dikkat; düğümler birbirine karışmaz."""
    def __init__(self, d_model, n_tokens, nhead, dim_feedforward, dropout, num_layers=2):
        super().__init__()
        assert d_model % n_tokens == 0
        self.n_tokens = n_tokens
        self.d_tok = d_model // n_tokens
        assert self.d_tok % nhead == 0, "d_model / n_tokens, nhead'e bölünmeli"
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, self.d_tok))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=self.d_tok, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        N = x.shape[0]
        t = x.view(N, self.n_tokens, self.d_tok) + self.pos
        t = self.enc(t)
        return self.norm(t.reshape(N, -1) + x)


class FeatureAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, n_tokens=8, num_layers=2, homogeneous=False):
        super().__init__()
        make = lambda: FeatureTokenAttention(d_model, n_tokens, nhead, dim_feedforward, dropout, num_layers)
        if homogeneous:
            m = make()
            mods = {nt: m for nt in TARGET_NTYPES}
        else:
            mods = {nt: make() for nt in TARGET_NTYPES}
        self.apply_ = HeteroNodeApply(mods)

    def forward(self, h):
        out = dict(h)
        out.update(self.apply_({nt: h[nt] for nt in TARGET_NTYPES if nt in h}))
        return out


# ----------------------------------------------------------------------------- tahmin başlığı
class GatedPredictionHead(nn.Module):
    """Özellik kapısı (sigmoid) + saf Linear. Sonda aktivasyon/normalizasyon YOK. Yalnızca hedef tipler."""
    def __init__(self, d_model, out_feats, hidden=None, homogeneous=False):
        super().__init__()
        hidden = hidden or d_model
        mk_gate = lambda: nn.Sequential(nn.Linear(d_model, hidden), nn.LeakyReLU(),
                                        nn.Linear(hidden, d_model), nn.Sigmoid())
        mk_out = lambda: nn.Linear(d_model, out_feats)
        if homogeneous:
            g, o = mk_gate(), mk_out()
            self.gate = nn.ModuleDict({nt: g for nt in TARGET_NTYPES})
            self.out = nn.ModuleDict({nt: o for nt in TARGET_NTYPES})
        else:
            self.gate = nn.ModuleDict({nt: mk_gate() for nt in TARGET_NTYPES})
            self.out = nn.ModuleDict({nt: mk_out() for nt in TARGET_NTYPES})
        self.last_gate = {}

    def forward(self, h):
        res = {}
        for nt in TARGET_NTYPES:
            if nt not in h:
                continue
            w = self.gate[nt](h[nt])
            self.last_gate[nt] = w.detach()
            res[nt] = self.out[nt](h[nt] * w)
        return res


# ----------------------------------------------------------------------------- ana model
class TrajectoryModel(nn.Module):
    def __init__(self, encoder="gru", d_model=128, n_heads=4, dim_feedforward=256, dropout=0.1,
                 t_obs=10, t_fut=80, aggregate="mean", fusion="gate", n_tokens=8,
                 agent_frame=True, feat_scale=(10., 10., 10., 10., 1., 1., 3., 3.),
                 graph_mode="hetero", use_ego=True, homogeneous=False, type_embedding=False):
        """
        graph_mode : 'hetero' (varsayılan) | 'shared' | 'homo'  — GraphInteractionLayer açıklamasına bakın.
                     'shared' ve 'homo' modlarında zaman kodlayıcı, özellik dikkati ve tahmin başlığı da
                     tüm tipler için ortaktır (tipe özgü parametre yoktur).
        use_ego    : False -> ego düğümünden çıkan kenarlar kullanılmaz
        homogeneous: geriye uyumluluk; True ise graph_mode='shared' (önceki --homogeneous koşusu)
        type_embedding : True -> zaman kodlayıcı çıkışına tip başına öğrenilebilir d_model vektörü eklenir.
                     Tip bilgisini parametreleri bölmeden verir; shared/homo modlarıyla anlamlıdır.
        """
        super().__init__()
        if homogeneous and graph_mode == "hetero":
            graph_mode = "shared"
        self.graph_mode = graph_mode
        shared = graph_mode != "hetero"
        self.t_obs, self.t_fut = t_obs, t_fut
        self.agent_frame = agent_frame
        self.register_buffer("feat_scale", torch.tensor(feat_scale, dtype=torch.float32).view(1, 1, FEAT_NUM))

        self.type_emb = None
        if type_embedding:
            self.type_emb = nn.ParameterDict({nt: nn.Parameter(torch.zeros(d_model)) for nt in NTYPES})
            for p in self.type_emb.values():
                nn.init.trunc_normal_(p, std=0.02)

        mk_enc = lambda: TemporalEncoder(encoder, IN_CH, d_model, t_obs, dropout=dropout)
        if shared:
            enc = mk_enc()
            self.temporal = HeteroNodeApply({nt: enc for nt in NTYPES})
        else:
            self.temporal = HeteroNodeApply({nt: mk_enc() for nt in NTYPES})
        self.interaction = GraphInteractionLayer(d_model, n_heads, dropout, aggregate, fusion, graph_mode, use_ego)
        self.feat_attn = FeatureAttentionLayer(d_model, n_heads, dim_feedforward, dropout, n_tokens,
                                               homogeneous=shared)
        self.head = GatedPredictionHead(d_model, t_fut * 2, homogeneous=shared)

    # ---- yardımcılar
    @staticmethod
    def _rot(v, c, s):
        """v: (..., 2), c/s: yayınlanabilir; (c, s) = (cos θ, sin θ) ile +θ döndürür."""
        return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)

    def _prepare_inputs(self, g):
        """Gözlemi 'şimdi' konumuna/heading'ine göre ajan çerçevesine çevir, maske kanalı ekle."""
        T, F = self.t_obs, FEAT_NUM
        x, frames = {}, {}
        for nt in g.ntypes:
            N = g.num_nodes(nt)
            if N == 0:
                continue
            obs = g.nodes[nt].data["obs"].view(N, T, F)
            m = g.nodes[nt].data["obs_mask"].view(N, T, 1)
            cur_xy = g.nodes[nt].data["cur_xy"].view(N, 1, 2)
            yaw = g.nodes[nt].data["cur_yaw"].view(N, 1) if self.agent_frame else torch.zeros(N, 1, device=obs.device)
            c, s = torch.cos(yaw), torch.sin(yaw)          # (N,1)

            pos = self._rot(obs[..., 0:2] - cur_xy, c, -s)   # -yaw ile döndür
            vel = self._rot(obs[..., 2:4], c, -s)
            acc = self._rot(obs[..., 6:8], c, -s)
            ang = torch.atan2(obs[..., 5], obs[..., 4]) - yaw
            hd = torch.stack([torch.cos(ang), torch.sin(ang)], -1)

            feat = torch.cat([pos, vel, hd, acc], -1) / self.feat_scale
            feat = feat * m                                   # eksik adımlar tamamen 0
            x[nt] = torch.cat([feat, m], -1)                  # (N, T, F+1)
            frames[nt] = (cur_xy.view(N, 1, 2), c, s)
        return x, frames

    def forward(self, g):
        x, frames = self._prepare_inputs(g)
        h = self.temporal(x)                                  # {nt: (N, d)}
        if self.type_emb is not None:
            h = {nt: v + self.type_emb[nt] for nt, v in h.items()}
        h = self.interaction(g, h)
        h = self.feat_attn(h)
        disp = self.head(h)                                   # {hedef nt: (N, t_fut*2)} ajan çerçevesi

        out = {}
        for nt, d in disp.items():
            N = d.shape[0]
            step = d.view(N, self.t_fut, 2)
            local = torch.cumsum(step, dim=1)                 # 'şimdi'ye göre konum
            cur_xy, c, s = frames[nt]
            out[nt] = cur_xy + self._rot(local, c, s)         # +yaw ile geri döndür, global
        return out
