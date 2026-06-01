import time
import math
from functools import partial
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

# an alternative for mamba_ssm (in which causal_conv1d is needed)
try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"


# --------------------------------------------------------
# Helper: FLOPs calculation (Keep original)
# --------------------------------------------------------
def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    import numpy as np
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop

    assert not with_complex
    flops = 0
    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
    in_for_flops = B * D * N
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops


# --------------------------------------------------------
# New Module: ECA (Efficient Channel Attention)
# 用于跳跃连接前的特征清洗 (Pre-cleaning for Skip Connections)
# --------------------------------------------------------
class ECA_Layer(nn.Module):
    """
    ECA Module: Efficient Channel Attention
    Uses adaptive 1D convolution to capture local cross-channel interaction.
    """

    def __init__(self, channels, gamma=2, b=1):
        super(ECA_Layer, self).__init__()
        # Adaptive kernel size k based on channel dimension
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k_size = t if t % 2 else t + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 1D Conv: Input (N, 1, C), Output (N, 1, C)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, H, W, C) -> Need to adapt for 1D Conv

        # 1. GAP: (B, H, W, C) -> (B, 1, 1, C) -> (B, 1, C)
        y = x.mean(dim=[1, 2], keepdim=True).squeeze(2)

        # 2. 1D Conv expects (Batch, Channel_in, Seq_Len)
        # Here we treat 'C' as Seq_Len. Input: (B, 1, C)
        y = self.conv(y)  # (B, 1, C)

        # 3. Sigmoid
        y = self.sigmoid(y)  # (B, 1, C)

        # 4. Reshape for broadcasting: (B, 1, 1, C)
        y = y.unsqueeze(1)

        # 5. Re-weighting
        return x * y


# --------------------------------------------------------
# New Module: MPSK Block
# 用于 HybridPatchExpand 的 Path B，替代简单 CNN
# --------------------------------------------------------
class MPSK_Block(nn.Module):
    """
    MPSK Block:
    Multi-scale Pyramid Feature Extraction with SK Attention.
    Branches: 1x1, 3x3, 5x5
    """

    def __init__(self, dim):
        super().__init__()

        # --- Branches ---
        # Branch 1: 1x1 Conv (Texture/Channel info)
        self.conv1x1 = nn.Conv2d(dim, dim, kernel_size=1)

        # Branch 2: 3x3 Depthwise Conv (Local details)
        self.conv3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.bn3x3 = nn.GroupNorm(8, dim)  # 将通道分成 8 组进行归一化
        self.act3x3 = nn.GELU()

        # Branch 3: 5x5 Depthwise Conv (Global structure)
        self.conv5x5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.bn5x5 = nn.GroupNorm(8, dim)
        self.act5x5 = nn.GELU()

        # --- SK Attention Mechanism ---
        self.gap = nn.AdaptiveAvgPool2d(1)
        reduced_dim = max(dim // 4, 32)

        # FC layers for weight generation
        self.fc1 = nn.Linear(dim, reduced_dim)
        self.fc2 = nn.Linear(reduced_dim, dim * 3)  # Output 3 weights per channel
        self.softmax = nn.Softmax(dim=1)

        # Final projection to ensure feature integration
        self.project = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape

        # 1. Split & Transform
        u1 = self.conv1x1(x)

        u2 = self.conv3x3(x)
        u2 = self.bn3x3(u2)
        u2 = self.act3x3(u2)

        u3 = self.conv5x5(x)
        u3 = self.bn5x5(u3)
        u3 = self.act5x5(u3)

        # 2. Fuse for Attention
        u_sum = u1 + u2 + u3

        # 3. Generate Weights (SK)
        s = self.gap(u_sum).flatten(1)  # (B, C)
        z = self.fc1(s)  # (B, reduced_dim)
        z = F.relu(z)
        weights = self.fc2(z)  # (B, 3*C)
        weights = weights.view(b, 3, c, 1, 1)  # (B, 3, C, 1, 1)
        weights = self.softmax(weights)  # Softmax over branches

        # 4. Select & Aggregation
        u_stack = torch.stack([u1, u2, u3], dim=1)  # (B, 3, C, H, W)
        v = torch.sum(weights * u_stack, dim=1)  # (B, C, H, W)

        return self.project(v)


class Lite_MPSK_Block(nn.Module):
    """
    轻量级多尺度金字塔特征提取块 (Lite-MPSK)
    专为嵌入 VSSBlock 主干计算流设计，直接处理 (B, H, W, C) 格式张量
    """

    def __init__(self, dim):
        super().__init__()
        # 并行多尺度分支 (保留 Depthwise 属性以极小化参数量)
        self.conv1x1 = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        self.conv3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.bn3x3 = nn.BatchNorm2d(dim)

        self.conv5x5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.bn5x5 = nn.BatchNorm2d(dim)

        self.act = nn.GELU()

        # 轻量级 SK 注意力机制
        self.gap = nn.AdaptiveAvgPool2d(1)
        # 激进降维：在 Lite 版本中采用更高的压缩率以保证运算效率
        reduced_dim = max(dim // 8, 16)

        self.fc1 = nn.Linear(dim, reduced_dim)
        self.fc2 = nn.Linear(reduced_dim, dim * 3)
        self.softmax = nn.Softmax(dim=1)

        self.project = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        # 预处理：(B, H, W, C) -> (B, C, H, W) 适配卷积操作
        x = x.permute(0, 3, 1, 2).contiguous()
        b, c, h, w = x.shape

        # 多尺度特征提取
        u1 = self.conv1x1(x)
        u2 = self.act(self.bn3x3(self.conv3x3(x)))
        u3 = self.act(self.bn5x5(self.conv5x5(x)))

        # 融合与注意力权重计算
        u_sum = u1 + u2 + u3
        s = self.gap(u_sum).flatten(1)  # (B, C)
        z = F.relu(self.fc1(s))
        weights = self.softmax(self.fc2(z).view(b, 3, c, 1, 1))

        # 动态特征聚合
        u_stack = torch.stack([u1, u2, u3], dim=1)
        v = torch.sum(weights * u_stack, dim=1)

        out = self.project(v)

        # 格式复原：(B, C, H, W) -> (B, H, W, C)
        return out.permute(0, 2, 3, 1).contiguous()
# --------------------------------------------------------
# Innovation 1: Adaptive Skip Connection (Existing)
# --------------------------------------------------------
class AdaptiveSkipConnection(nn.Module):
    """
    创新点1：自适应跳跃连接 (适配 VM-UNet 的 B,H,W,C 格式)
    """

    def __init__(self, dim):
        super().__init__()
        self.gating_network = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, x_deep, x_shallow):
        B, H, W, C = x_deep.shape
        # 1. 融合信息
        x_combined = x_deep + x_shallow
        # 2. 计算权重
        pooled_features = x_combined.mean(dim=[1, 2])  # (B, C)
        weights = self.gating_network(pooled_features)  # (B, 2)
        # 3. 提取权重
        w_deep = weights[:, 0].view(B, 1, 1, 1)
        w_shallow = weights[:, 1].view(B, 1, 1, 1)
        # 4. 加权融合
        fused_features = (w_deep * x_deep) + (w_shallow * x_shallow)
        return fused_features


# --------------------------------------------------------
# Innovation 2: Hybrid Patch Expand (Upgraded with MPSK)
# --------------------------------------------------------
class HybridPatchExpand(nn.Module):
    """
    创新点2升级版：并行混合上采样
    Path A: Transformer Path (Rearrange)
    Path B: CNN Path (Upgraded to MPSK Block)
    """

    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim  # 目标维度
        self.input_dim = dim * 2  # 实际输入维度
        self.dim_scale = dim_scale

        # --- Path A: Transformer Path ---
        self.expand = nn.Linear(self.input_dim, 2 * self.input_dim, bias=False)
        self.norm_trans = norm_layer(self.input_dim // 2)

        # --- Path B: CNN Path (MPSK Enhanced) ---
        self.cnn_up = nn.Upsample(scale_factor=dim_scale, mode='bilinear', align_corners=False)

        # [核心修改] 使用 MPSK Block 替代简单的 Conv Sequential
        # 输入维度转换: input_dim -> input_dim (inside MPSK)
        self.mpsk = MPSK_Block(self.input_dim)

        # 降维投影: input_dim -> dim
        self.cnn_proj = nn.Conv2d(self.input_dim, self.input_dim // 2, kernel_size=1, bias=False)

        # --- Fusion Layer ---
        self.fusion = nn.Sequential(
            nn.Linear(self.input_dim, self.dim, bias=False),
            norm_layer(self.dim)
        )

    def forward(self, x):
        B, H, W, C = x.shape

        # ---------------- Path A: Transformer ----------------
        x_t = self.expand(x)  # (B, H, W, 2C)
        x_t = rearrange(x_t, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C // 2)
        x_t = self.norm_trans(x_t)  # (B, 2H, 2W, C/2)

        # ---------------- Path B: CNN (MPSK) ----------------
        # 1. Permute to (B, C, H, W) for CNN ops
        x_c = x.permute(0, 3, 1, 2)
        # 2. Upsample Spatial Dims
        x_c = self.cnn_up(x_c)  # (B, C, 2H, 2W)
        # 3. Apply MPSK (Multi-scale Feature Extraction + SK Fusion)
        x_c = self.mpsk(x_c)  # (B, C, 2H, 2W)
        # 4. Project Dimension
        x_c = self.cnn_proj(x_c)  # (B, C/2, 2H, 2W)
        # 5. Permute back
        x_c = x_c.permute(0, 2, 3, 1)  # (B, 2H, 2W, C/2)

        # ---------------- Fusion ----------------
        out = torch.cat([x_t, x_c], dim=-1)  # (B, 2H, 2W, C)
        out = self.fusion(out)  # (B, 2H, 2W, dim)

        return out


# --------------------------------------------------------
# Standard VSS Components (Mamba)
# --------------------------------------------------------

class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        SHAPE_FIX = [-1, -1]
        if (W % 2 != 0) or (H % 2 != 0):
            SHAPE_FIX[0] = H // 2
            SHAPE_FIX[1] = W // 2

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]

        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, H // 2, W // 2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class Final_PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale,
                      c=C // self.dim_scale)
        x = self.norm(x)
        return x


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.forward_core = self.forward_corev0
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True, return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x


class VSSBlock_Decoder(nn.Module):
    """
    强化版解码器块：并行双路径设计 (Mamba + Lite_MPSK)
    """

    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)

        # Path A: 全局状态空间路径 (Mamba)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)

        # Path B: 局部多尺度空间路径 (CNN)
        # self.local_mpsk = Lite_MPSK_Block(dim=hidden_dim)
        self.local_mpsk = Lite_MPSK_Block(dim=hidden_dim)

        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        x_norm = self.ln_1(input)

        # 并行计算
        x_mamba = self.self_attention(x_norm)
        x_local = self.local_mpsk(x_norm)

        # 特征融合：采用逐元素相加(Element-wise Add)以避免增加额外参数
        x_fused = x_mamba + x_local

        # 残差连接
        x = input + self.drop_path(x_fused)
        return x

# class VSSBlock_Decoder(nn.Module):
#     """
#     强化版解码器块：并行双路径设计 (Mamba + 原始 MPSK)
#     """
#
#     def __init__(
#             self,
#             hidden_dim: int = 0,
#             drop_path: float = 0,
#             norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
#             attn_drop_rate: float = 0,
#             d_state: int = 16,
#             **kwargs,
#     ):
#         super().__init__()
#         self.ln_1 = norm_layer(hidden_dim)
#
#         # Path A: 全局状态空间路径 (Mamba)
#         self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
#
#         # Path B: 局部多尺度空间路径 (CNN) -> 使用原始的 MPSK_Block
#         self.local_mpsk = MPSK_Block(dim=hidden_dim)
#
#         self.drop_path = DropPath(drop_path)
#
#     def forward(self, input: torch.Tensor):
#         x_norm = self.ln_1(input)
#
#         # 并行计算
#         # Path A: Mamba 处理 (B, H, W, C)
#         x_mamba = self.self_attention(x_norm)
#
#         # Path B: MPSK 处理
#         # 1. 维度转换: (B, H, W, C) -> (B, C, H, W)
#         x_local_in = x_norm.permute(0, 3, 1, 2).contiguous()
#         # 2. MPSK 前向传播
#         x_local_out = self.local_mpsk(x_local_in)
#         # 3. 维度还原: (B, C, H, W) -> (B, H, W, C)
#         x_local = x_local_out.permute(0, 2, 3, 1).contiguous()
#
#         # 特征融合：采用逐元素相加(Element-wise Add)
#         x_fused = x_mamba + x_local
#
#         # 残差连接
#         x = input + self.drop_path(x_fused)
#         return x

class VSSLayer(nn.Module):
    def __init__(
            self,
            dim,
            depth,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=None,
            use_checkpoint=False,
            d_state=16,
            **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])

        if True:
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_()
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))

            self.apply(_init_weights)

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class VSSLayer_up(nn.Module):
    """
    Improved Decoder Layer
    Supports:
    1. Hybrid Patch Expand (with MPSK)
    2. Adaptive Skip Connection (with ECA)
    """

    def __init__(
            self,
            dim,
            depth,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            upsample=None,
            use_checkpoint=False,
            d_state=16,
            **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        # 1. Upsample (Now using MPSK-Enhanced HybridPatchExpand)
        if upsample is not None:
            self.upsample = upsample(dim=dim, norm_layer=norm_layer)
        else:
            self.upsample = None

        # self.blocks = nn.ModuleList([
        #     VSSBlock(
        #         hidden_dim=dim,
        #         drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
        #         norm_layer=norm_layer,
        #         attn_drop_rate=attn_drop,
        #         d_state=d_state,
        #     )
        #     for i in range(depth)])
        # 修改：使用专属的解码块
        self.blocks = nn.ModuleList([
            VSSBlock_Decoder(  # <--- 核心修改：使用专属的解码块
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])

        if True:
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_()
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))

            self.apply(_init_weights)

    def forward(self, x, skip=None, adaptive_skip_module=None, eca_module=None):
        # 1. Upsample
        if self.upsample is not None:
            x = self.upsample(x)

        # 2. Skip Connection Logic
        if skip is not None:
            # Step A: Apply ECA Cleansing to Skip Feature
            if eca_module is not None:
                skip = eca_module(skip)

            # Step B: Apply Adaptive Gating Fusion
            if adaptive_skip_module is not None:
                x = adaptive_skip_module(x, skip)
            else:
                x = x + skip

        # 3. VSS Blocks
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x


class VSSM(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, num_classes=1000, depths=[2, 2, 9, 2], depths_decoder=[2, 9, 2, 2],
                 dims=[96, 192, 384, 768], dims_decoder=[768, 384, 192, 96], d_state=16, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, **kwargs):
        super().__init__()
        print("Initializing Enhanced VSSM with:")
        print("1. AGSC (Adaptive Gated Skip Connection)")
        print("2. PHU with MPSK (Multi-scale Pyramid Hybrid Upsampling)")
        print("3. ECA (Efficient Channel Attention for Skips)")

        self.num_classes = num_classes
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims

        self.patch_embed = PatchEmbed2D(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
                                        norm_layer=norm_layer if patch_norm else None)

        self.ape = False
        if self.ape:
            self.patches_resolution = self.patch_embed.patches_resolution
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, *self.patches_resolution, self.embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # --- Encoder ---
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        # --- Decoder ---
        self.layers_up = nn.ModuleList()
        self.adaptive_skips = nn.ModuleList()
        self.eca_layers = nn.ModuleList()  # Store ECA modules

        for i_layer in range(self.num_layers):
            # Upsample Layer: Use HybridPatchExpand (which now contains MPSK)
            layer = VSSLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=HybridPatchExpand if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers_up.append(layer)

            # Skip Connection Modules
            if i_layer != 0:
                # The channel dim for skip is from encoder (dims_decoder[i_layer] matches this)
                current_dim = dims_decoder[i_layer]
                self.adaptive_skips.append(AdaptiveSkipConnection(current_dim))
                self.eca_layers.append(ECA_Layer(current_dim))
            else:
                self.adaptive_skips.append(nn.Identity())
                self.eca_layers.append(nn.Identity())

        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4, norm_layer=norm_layer)
        self.final_conv = nn.Conv2d(dims_decoder[-1] // 4, num_classes, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        skip_list = []
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            skip_list.append(x)
            x = layer(x)
        return x, skip_list

    def forward_features_up(self, x, skip_list):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                skip = skip_list[-inx - 1]
                # Pass both AdaptiveSkip and ECA modules to the layer
                x = layer_up(x, skip=skip,
                             adaptive_skip_module=self.adaptive_skips[inx],
                             eca_module=self.eca_layers[inx])

        return x

    def forward_final(self, x):
        x = self.final_up(x)
        x = x.permute(0, 3, 1, 2)
        x = self.final_conv(x)
        return x

    def forward(self, x):
        x, skip_list = self.forward_features(x)
        x = self.forward_features_up(x, skip_list)
        x = self.forward_final(x)
        return x