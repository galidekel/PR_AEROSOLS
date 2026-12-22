from typing import List, Optional, Dict, Tuple
import torch
import torch.nn as nn


# --------------------------------------------------
# 3D patch embedding for route meteo branch
# No temporal patching if patch_size=(1, py, px)
# --------------------------------------------------
class PatchEmbed3D(nn.Module):
    def __init__(self, in_ch: int, patch_size=(1, 20, 20), embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        pt, py, px = patch_size
        self.proj = nn.Conv3d(
            in_channels=in_ch,
            out_channels=embed_dim,
            kernel_size=(pt, py, px),
            stride=(pt, py, px),
        )

    def forward(self, x):
        # x: [B, C, T, H, W]
        z = self.proj(x)                    # [B, D, Tp, Hp, Wp]
        B, D, Tp, Hp, Wp = z.shape
        z = z.flatten(2).transpose(1, 2)   # [B, Nt, D]
        return z, (Tp, Hp, Wp)


# --------------------------------------------------
# Cross-attention gate
# --------------------------------------------------
class CrossAttentionGate(nn.Module):
    def __init__(self, embed_dim: int, num_heads=1, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.out_norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, q, kv, need_weights=True):
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)

        out, attn = self.attn(
            query=qn,
            key=kvn,
            value=kvn,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        out = out + q
        out = out + self.mlp(self.out_norm(out))
        return out, attn


# --------------------------------------------------
# Simple Africa dust encoder (Option A)
# Input:  [B, T, 2, H, W]
# Output: [B, D]
# --------------------------------------------------
class DustSourceEncoder(nn.Module):
    def __init__(self, in_channels=2, embed_dim=256, dropout=0.0):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm3d(32),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm3d(64),

            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm3d(128),
        )

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, T, C, H, W] -> Conv3d expects [B, C, T, H, W]
        x = x.permute(0, 2, 1, 3, 4).contiguous()   # [B, 2, T, H, W]
        z = self.net(x)                             # [B, 128, T, H, W]
        z = self.pool(z)                            # [B, 128, 1, 1, 1]
        z = self.proj(z)                            # [B, D]
        return z


# --------------------------------------------------
# Route meteo encoder with per-channel space-time attention
# Input:  [B, T, C_r, H, W]
# Output: [B, C_r, D] + attn maps per channel
# --------------------------------------------------
class RouteMeteoEncoder(nn.Module):
    def __init__(
        self,
        channel_names: List[str],
        patch_size=(1, 20, 20),
        embed_dim=256,
        num_heads_space=1,
        dropout=0.0,
        T_in: int = 28,
        H: int = 180,
        W: int = 480,
        crop: bool = False,     # True: drop the remainder rows/cols so H, W need not divide the patch size (CAMS Africa grid is 61 x 63)
        pos_init_std: float = 0.02,   # initial std of the time / lat / lon position embeddings
    ):
        super().__init__()
        self.crop = crop
        self.channel_names = channel_names
        self.Nc = len(channel_names)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.pt, self.py, self.px = patch_size

        self.patch_embeds = nn.ModuleDict({
            ch: PatchEmbed3D(in_ch=1, patch_size=patch_size, embed_dim=embed_dim)
            for ch in channel_names
        })

        self.channel_tokens = nn.Parameter(torch.randn(self.Nc, embed_dim) * 0.02)

        self.channel_to_spacetime = CrossAttentionGate(
            embed_dim=embed_dim,
            num_heads=num_heads_space,
            dropout=dropout,
        )

        Tp = T_in // self.pt
        Hp = H   // self.py
        Wp = W   // self.px
        self.Tp, self.Hp, self.Wp = Tp, Hp, Wp

        self.time_embed    = nn.Embedding(Tp, embed_dim)
        self.lat_embed     = nn.Embedding(Hp, embed_dim)
        self.lon_embed     = nn.Embedding(Wp, embed_dim)
        # nn.Embedding starts at std 1: the three summed labels (std ~1.7) drowned the patch content (std ~0.6), so the
        # attention picked the same places whatever the weather. Start small (as in ViT) and let training raise it.
        for emb in (self.time_embed, self.lat_embed, self.lon_embed):
            nn.init.normal_(emb.weight, std=pos_init_std)

        # Pre-compute flat position indices — registered as buffer (no grad, moves with device)
        t_idx = torch.arange(Tp).repeat_interleave(Hp * Wp)
        h_idx = torch.arange(Hp).repeat(Tp).repeat_interleave(Wp)
        w_idx = torch.arange(Wp).repeat(Tp * Hp)
        self.register_buffer("t_idx", t_idx)
        self.register_buffer("h_idx", h_idx)
        self.register_buffer("w_idx", w_idx)

    def _get_pos_embed(self, Tp, Hp, Wp, device, dtype):
        pos = (self.time_embed(self.t_idx) +
               self.lat_embed(self.h_idx) +
               self.lon_embed(self.w_idx))   # [Nt, D]
        return pos.unsqueeze(0).to(dtype=dtype)  # [1, Nt, D]

    def forward(self, X, return_attn=True):
        # X: [B, T, C, H, W]
        B, T, C, H, W = X.shape
        if self.crop:
            X = X[..., : (H // self.py) * self.py, : (W // self.px) * self.px]
            B, T, C, H, W = X.shape
        if C != self.Nc:
            raise ValueError(f"Expected {self.Nc} route channels, got {C}")

        if (T % self.pt) != 0 or (H % self.py) != 0 or (W % self.px) != 0:
            raise ValueError("Route input dims must be divisible by patch_size.")

        Tp = T // self.pt
        Hp = H // self.py
        Wp = W // self.px
        pos = self._get_pos_embed(Tp, Hp, Wp, X.device, X.dtype)

        summaries = []
        attn_maps: Dict[str, torch.Tensor] = {}

        for i, ch_name in enumerate(self.channel_names):
            Xc = X[:, :, i:i+1, :, :]                    # [B,T,1,H,W]
            Xc = Xc.permute(0, 2, 1, 3, 4).contiguous() # [B,1,T,H,W]

            Pc, (Tp_, Hp_, Wp_) = self.patch_embeds[ch_name](Xc)
            Pc = Pc + pos

            qc = self.channel_tokens[i].view(1, 1, -1).expand(B, 1, -1)
            sc, a = self.channel_to_spacetime(qc, Pc, need_weights=return_attn)

            summaries.append(sc)

            if return_attn and a is not None:
                attn_maps[ch_name] = a.view(B, 1, Tp, Hp, Wp)

        S = torch.cat(summaries, dim=1)   # [B, C_r, D]
        meta = {"Tp": Tp, "Hp": Hp, "Wp": Wp}
        return S, attn_maps, meta


# --------------------------------------------------
# Full model: Africa dust + route meteo
# --------------------------------------------------
class PRAfricaDustRouteMeteoNet(nn.Module):
    """
    Shared backbone (dust encoder + route encoder + fusion) with one
    regression head PER AERONET STATION.

    Predictors are large-scale regional fields (ERA5/CAMS), so a given
    day's input is identical regardless of which PR station it's paired
    with — a per-station head can only learn a fixed calibration offset
    (e.g. correcting for a station's elevation), never real per-station
    physics. Auxiliary stations exist purely to give the shared backbone
    more gradient signal; only the primary station's head should ever be
    used to produce a real prediction — the other heads are training-only
    scaffolding and are ignored at inference.
    """
    def __init__(
        self,
        route_channel_names: List[str],
        station_names: List[str],
        route_patch_size=(1, 20, 20),
        embed_dim=256,
        num_heads_space=1,
        num_heads_fusion=1,
        dropout=0.0,
        out_dim=1,
        use_aeronet_at_t=False,
        aeronet_dim=0,
        T_in: int = 28,
        H_route: int = 180,
        W_route: int = 480,
        use_doy: bool = False,
        fusion: str = "attn",        # "attn": PR token cross-attends over the tokens (Gate 2).  "concat": project each token
        concat_dim: int = 8,         #         to concat_dim, concatenate all, MLP head (no attention weights)
        dust_encoder: str = "cnn",    # "cnn": one 3D-CNN token for the Africa dust.  "patch": patch the Africa CAMS dust like the ERA5 channels
        dust_patch_size=(1, 6, 7),   #         (one token per field: total AOD, dust AOD, each attending over its space-time patches)
        T_dust: int = 4,
        H_dust: int = 61,
        W_dust: int = 63,
        pos_init_std: float = 0.02,  # initial std of the position embeddings (matters only when training from scratch)
        mix_layers: int = 0,         # token mixing: this many self-attention layers over [dust, meteo channels (, doy)] tokens before fusion,
    ):                               #   so the dust source and the meteo fields can look at each other (0 = off, as before)
        super().__init__()
        if fusion not in ("attn", "concat"):
            raise ValueError(f"fusion must be 'attn' or 'concat', got {fusion!r}")
        self.fusion = fusion
        if dust_encoder not in ("cnn", "patch"):
            raise ValueError(f"dust_encoder must be 'cnn' or 'patch', got {dust_encoder!r}")
        self.dust_encoder_type = dust_encoder
        self.dust_token_names = ["dust_source"] if dust_encoder == "cnn" else ["cams_total", "cams_dust"]
        self.use_doy = use_doy   # extra Gate-2 token from (sin, cos) of the day of year

        if not station_names:
            raise ValueError("station_names must contain at least one station")
        self.station_names = list(station_names)

        self.use_aeronet_at_t = use_aeronet_at_t
        self.aeronet_dim = aeronet_dim

        if dust_encoder == "cnn":
            self.dust_encoder = DustSourceEncoder(
                in_channels=2,
                embed_dim=embed_dim,
                dropout=dropout,
            )
        else:
            self.dust_encoder = RouteMeteoEncoder(          # same per-channel space-time attention as the ERA5 branch
                channel_names=self.dust_token_names,         # X_dust channel order: [total AOD550, dust AOD550]
                patch_size=tuple(dust_patch_size),
                embed_dim=embed_dim,
                num_heads_space=num_heads_space,
                dropout=dropout,
                T_in=T_dust, H=H_dust, W=W_dust, crop=True, pos_init_std=pos_init_std,
            )

        self.route_encoder = RouteMeteoEncoder(
            channel_names=route_channel_names,
            patch_size=route_patch_size,
            embed_dim=embed_dim,
            num_heads_space=num_heads_space,
            dropout=dropout,
            T_in=T_in,
            H=H_route,
            W=W_route,
            pos_init_std=pos_init_std,
        )

        self.pr_token = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.mixers = nn.ModuleList([CrossAttentionGate(embed_dim, num_heads=num_heads_fusion, dropout=dropout) for _ in range(int(mix_layers))])
        if use_doy:
            self.doy_proj = nn.Sequential(nn.Linear(2, embed_dim), nn.LayerNorm(embed_dim))

        if fusion == "attn":
            self.pr_to_fused = CrossAttentionGate(
                embed_dim=embed_dim,
                num_heads=num_heads_fusion,
                dropout=dropout,
            )
            fused_dim = embed_dim
        else:
            n_tok = len(self.dust_token_names) + len(route_channel_names) + (1 if use_doy else 0)     # dust token(s) + channels (+ doy)
            self.tok_proj = nn.Sequential(nn.Linear(embed_dim, concat_dim), nn.LayerNorm(concat_dim))   # shared by all tokens
            fused_dim = n_tok * concat_dim                                    # identity = slot position

        head_in = fused_dim + (aeronet_dim if use_aeronet_at_t else 0)

        def make_head():
            return nn.Sequential(
                nn.LayerNorm(head_in),
                nn.Linear(head_in, head_in),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_in, out_dim),
            )

        self.heads = nn.ModuleDict({name: make_head() for name in self.station_names})

    def forward(
        self,
        X_dust,                      # [B, T, 2, H_d, W_d]
        X_route,                     # [B, T, C_r, H_r, W_r]
        station: str,                 # which station's head to use — never mix stations in one call
        aeronet_t=None,              # optional [B, aeronet_dim]
        return_attn=True,
        doy=None,                    # [B, 2] (sin, cos) of the day of year; required if use_doy
    ):
        if station not in self.heads:
            raise ValueError(f"Unknown station {station!r}; known heads: {list(self.heads.keys())}")
        B = X_dust.shape[0]

        # Dust source summary
        if self.dust_encoder_type == "cnn":
            z_dust_tok = self.dust_encoder(X_dust).unsqueeze(1)           # [B, 1, D]
            attn_dust, meta_dust = {}, None
        else:
            z_dust_tok, attn_dust, meta_dust = self.dust_encoder(X_dust, return_attn=return_attn)   # [B, 2, D] + per-field attention

        # Route summaries + route attention maps
        S_route, attn_route, meta_route = self.route_encoder(
            X_route, return_attn=return_attn
        )                                            # [B, C_r, D]

        # Fuse dust source with route summaries
        S_all = torch.cat([z_dust_tok, S_route], dim=1)   # [B, n_dust + C_r, D]
        if self.use_doy:
            if doy is None:
                raise ValueError("use_doy=True but doy=None")
            S_all = torch.cat([S_all, self.doy_proj(doy.to(S_all.dtype)).unsqueeze(1)], dim=1)   # [B, 2 + C_r, D]

        for mixer in self.mixers:                          # dust <-> meteo token interaction (self-attention over all tokens)
            S_all, _ = mixer(S_all, S_all, need_weights=False)

        if self.fusion == "attn":
            pr = self.pr_token.view(1, 1, -1).expand(B, 1, -1)
            z, attn_fusion = self.pr_to_fused(pr, S_all, need_weights=return_attn)
            z0 = z[:, 0, :]   # [B, D]
        else:
            z0 = self.tok_proj(S_all).flatten(1)      # [B, n_tok * concat_dim]; fixed slot per token
            attn_fusion = None                         # no fusion attention in this mode

        if self.use_aeronet_at_t:
            if aeronet_t is None:
                raise ValueError("use_aeronet_at_t=True but aeronet_t=None")
            if aeronet_t.shape != (B, self.aeronet_dim):
                raise ValueError(
                    f"aeronet_t must be [B,{self.aeronet_dim}], got {tuple(aeronet_t.shape)}"
                )
            z0 = torch.cat([z0, aeronet_t.to(z0.dtype)], dim=1)

        y_hat = self.heads[station](z0)

        if return_attn:
            meta = {
                "route_channels": self.route_encoder.channel_names,
                "meta_route": meta_route,
                "fusion_token_names": self.dust_token_names + self.route_encoder.channel_names + (["doy"] if self.use_doy else []),
                "dust_attn": attn_dust,       # patch mode only: {field: [B,1,Tp,Hp,Wp]} on the Africa grid (its own, coarser grid)
                "meta_dust": meta_dust,
            }
            return y_hat, attn_route, attn_fusion, meta

        return y_hat