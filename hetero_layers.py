"""
hetero_layers.py
----------------
Değişken yapılı heterojen graflar için sarmalayıcı katmanlar.

* HeteroGraphConv : her ilişki (ya da hedef tip) için ayrı DGL konvolüsyonu; hedef tipte birleştirme.
                    Grafta olmayan / boş ilişkiler atlanır, mesaj almayan tipler (ör. ego) değişmeden geçer.
                    Çok başlı çıktı (N, H, d) başlık ortalaması ile (N, d)'ye indirgenir.
* HeteroNodeApply : tip başına ayrı nn.Module (Linear, LayerNorm, dikkat...) uygular.

Tüm katmanlar dgl.batch ile birleştirilmiş graflarda da çalışır.
"""

import torch as th
import torch.nn as nn


def _reduce_heads(x, how):
    if x.dim() == 3:                       # (N, H, d)
        return x.mean(1) if how == "mean" else x.flatten(1)
    return x


class HeteroGraphConv(nn.Module):
    def __init__(self, mods, key="etype", aggregate="mean", head_reduce="mean", skip_src_types=()):
        """
        mods       : {etype -> module} (key='etype') ya da {dst_ntype -> module} (key='dsttype')
                     Aynı modül nesnesi birden çok anahtara verilebilir (ağırlık paylaşımı / homojen ablation).
        aggregate  : aynı hedef tipe gelen farklı ilişkilerin birleştirilmesi: mean | sum | max
        head_reduce: GAT başlıkları: mean | concat
        skip_src_types: bu kaynak tiplerden gelen ilişkiler işlenmez (ör. ('0',) -> ego kenarları kapalı)
        """
        super().__init__()
        assert key in ("etype", "dsttype")
        assert aggregate in ("mean", "sum", "max")
        self.key = key
        self.aggregate = aggregate
        self.head_reduce = head_reduce
        self.skip_src_types = set(skip_src_types)
        self.mods = nn.ModuleDict({str(k): v for k, v in mods.items()})
        for m in self.mods.values():
            fn = getattr(m, "set_allow_zero_in_degree", None)
            if callable(fn):
                fn(True)

    def forward(self, g, h):
        out = {nt: [] for nt in g.ntypes}
        for s, e, d in g.canonical_etypes:
            if s not in h or d not in h or s in self.skip_src_types:
                continue
            key = e if self.key == "etype" else d
            if key not in self.mods:
                continue
            rel = g[s, e, d]
            if rel.num_edges() == 0:
                continue
            mod = self.mods[key]
            y = mod(rel, (h[s], h[d]))
            out[d].append(_reduce_heads(y, self.head_reduce))

        res = {}
        for nt, lst in out.items():
            if nt not in h:
                continue
            if not lst:                    # mesaj almayan tip: değişmeden geç (ego)
                res[nt] = h[nt]
                continue
            st = th.stack(lst, 0)          # (R, N, d)
            if self.aggregate == "mean":
                res[nt] = st.mean(0)
            elif self.aggregate == "sum":
                res[nt] = st.sum(0)
            else:
                res[nt] = st.max(0)[0]
        return res


class HeteroNodeApply(nn.Module):
    def __init__(self, mods):
        super().__init__()
        self.mods = nn.ModuleDict({str(k): v for k, v in mods.items()})

    def forward(self, h):
        return {nt: self.mods[nt](x) for nt, x in h.items() if nt in self.mods}
