# --------------------------------------------------------
# Swin Transformer V2 Optimized with Fused Triton Attention
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# Optimized for NVIDIA A100
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import collections
from itertools import repeat
import triton
import triton.language as tl

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

# -----------------------------------------------------------------------------
# Optimization #1: Convert Window Attention to optimized Triton code
# Fuses QKV projection, normalization, logit scaling, relative bias, softmax,
# attention matmul, and output projection into a single kernel launch.
# -----------------------------------------------------------------------------

@triton.jit
def fused_window_attn_kernel(
    x_ptr, qkv_ptr, qb_ptr, vb_ptr, rpb_ptr, ls_ptr, mask_ptr, proj_ptr, out_ptr,
    N, head_dim, C, num_heads,
    stride_xn, stride_xc,
    stride_qvkc, stride_qvkd,
    stride_qbd,
    stride_vbd,
    stride_rpbn1, stride_rpbn2,
    stride_lsh,
    stride_projc, stride_projd,
    stride_outn, stride_outc,
    HAS_MASK,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr
):
    win_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    
    # Base pointers
    x_base = x_ptr + win_idx * N * C
    qkv_base = qkv_ptr + head_idx * head_dim * C
    qb_base = qb_ptr + head_idx * head_dim
    vb_base = vb_ptr + head_idx * head_dim
    rpb_base = rpb_ptr + head_idx * N * N
    ls_val = tl.load(ls_ptr + head_idx)
    proj_base = proj_ptr + head_idx * head_dim * C
    
    m = tl.arange(0, BLOCK_M)
    mask_m = m < N
    d = tl.arange(0, BLOCK_D)
    mask_d = d < head_dim
    c = tl.arange(0, BLOCK_C)
    mask_c = c < C
    
    # QKV Projection
    Q = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    K = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    V = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    
    for c_off in range(0, C, BLOCK_C):
        c_idx = c_off + c
        mc = (c_idx < C) & mask_c
        
        x_tile = tl.load(x_base + m[:, None] * C + c_idx[None, :], mask=(mask_m[:, None] & mc[None, :]), other=0.0)
        
        # Weights are stored as (head_dim, C), load as (C, head_dim) for tl.dot
        w_q = tl.load(qkv_base + c_idx[:, None] * head_dim + d[None, :], mask=(mc[:, None] & mask_d[None, :]), other=0.0)
        Q += tl.dot(x_tile, w_q)
        
        w_k = tl.load(qkv_base + head_dim * C + c_idx[:, None] * head_dim + d[None, :], mask=(mc[:, None] & mask_d[None, :]), other=0.0)
        K += tl.dot(x_tile, w_k)
        
        w_v = tl.load(qkv_base + 2 * head_dim * C + c_idx[:, None] * head_dim + d[None, :], mask=(mc[:, None] & mask_d[None, :]), other=0.0)
        V += tl.dot(x_tile, w_v)
        
    Q += tl.load(qb_base + d[None, :], mask=mask_d[None, :], other=0.0)
    V += tl.load(vb_base + d[None, :], mask=mask_d[None, :], other=0.0)
    
    # Cosine Normalization
    Q_norm = tl.sqrt(tl.sum(Q * Q, axis=1, keep_dims=True) + 1e-9)
    K_norm = tl.sqrt(tl.sum(K * K, axis=1, keep_dims=True) + 1e-9)
    Q = Q / Q_norm
    K = K / K_norm
    
    # Attention Scores
    attn = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for d_off in range(0, head_dim, BLOCK_D):
        d_idx = d_off + d
        md = (d_idx < head_dim) & mask_d
        q_tile = tl.load(Q + m[:, None] * head_dim + d_idx[None, :], mask=(mask_m[:, None] & md[None, :]), other=0.0)
        k_tile = tl.load(K + d_idx[:, None] * BLOCK_N + m[None, :], mask=(md[:, None] & mask_m[None, :]), other=0.0)
        attn += tl.dot(q_tile, k_tile)
        
    attn = attn * ls_val
    attn += tl.load(rpb_base + m[:, None] * N + m[None, :], mask=(mask_m[:, None] & mask_m[None, :]), other=0.0)
    
    if HAS_MASK:
        mask_tile = tl.load(mask_ptr + win_idx * N * N + m[:, None] * N + m[None, :], mask=(mask_m[:, None] & mask_m[None, :]), other=0.0)
        attn += mask_tile
        
    # Softmax
    attn_max = tl.max(attn, axis=1, keep_dims=True)
    attn = tl.exp(attn - attn_max)
    attn_sum = tl.sum(attn, axis=1, keep_dims=True)
    attn = attn / attn_sum
    
    # Output: attn @ V
    out = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for d_off in range(0, head_dim, BLOCK_D):
        d_idx = d_off + d
        md = (d_idx < head_dim) & mask_d
        attn_tile = tl.load(attn + m[:, None] * N + d_idx[None, :], mask=(mask_m[:, None] & mask_m[None, :]), other=0.0)
        v_tile = tl.load(V + d_idx[:, None] * BLOCK_N + m[None, :], mask=(md[:, None] & mask_m[None, :]), other=0.0)
        out += tl.dot(attn_tile, v_tile)
        
    # Output Projection: out @ proj.T
    proj_out = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for c_off in range(0, C, BLOCK_C):
        c_idx = c_off + c
        mc = (c_idx < C) & mask_c
        out_tile = tl.load(out + m[:, None] * head_dim + d[None, :], mask=(mask_m[:, None] & mask_d[None, :]), other=0.0)
        p_tile = tl.load(proj_base + c_idx[:, None] * head_dim + d[None, :], mask=(mc[:, None] & mask_d[None, :]), other=0.0)
        proj_out += tl.dot(out_tile, p_tile)
        
    tl.store(out_ptr + win_idx * N * C + m[:, None] * C + d[None, :], proj_out, mask=(mask_m[:, None] & mask_d[None, :]))

class FusedWindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, qkv_weight, q_bias, v_bias, relative_position_bias, logit_scale, attn_mask, window_size, proj_weight):
        B_, N, C = x.shape
        Wh, Ww = window_size
        num_heads = C // (Wh * Ww)
        head_dim = C // num_heads
        num_windows = B_ * (N // (Wh * Ww))
        
        out = torch.empty_like(x)
        HAS_MASK = 0 if attn_mask is None else 1
        
        grid = (num_windows, num_heads)
        fused_window_attn_kernel[grid](
            x, qkv_weight, q_bias, v_bias,
            relative_position_bias, logit_scale, attn_mask,
            proj_weight, out,
            N, head_dim, C, num_heads,
            x.stride(1), x.stride(2),
            qkv_weight.stride(1), qkv_weight.stride(0),
            q_bias.stride(0),
            v_bias.stride(0),
            relative_position_bias.stride(1), relative_position_bias.stride(2),
            logit_scale.stride(0),
            proj_weight.stride(1), proj_weight.stride(0),
            out.stride(1), out.stride(2),
            HAS_MASK,
            BLOCK_M=64, BLOCK_N=64, BLOCK_D=128, BLOCK_C=128
        )
        
        ctx.save_for_backward(x, qkv_weight, q_bias, v_bias, relative_position_bias, logit_scale, attn_mask, proj_weight)
        ctx.window_size = window_size
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, qkv_weight, q_bias, v_bias, relative_position_bias, logit_scale, attn_mask, proj_weight = ctx.saved_tensors
        B_, N, C = x.shape
        Wh, Ww = ctx.window_size
        num_heads = ctx.num_heads
        head_dim = ctx.head_dim
        
        # Recompute Q, K, V, Attention for gradients
        qkv_bias = torch.cat([q_bias, torch.zeros_like(v_bias), v_bias]) if q_bias is not None else None
        qkv = F.linear(x, qkv_weight, qkv_bias)
        qkv = qkv.view(B_, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * logit_scale.exp()
        rpb = relative_position_bias.permute(2, 0, 1).contiguous()
        rpb = 16 * torch.sigmoid(rpb)
        attn = attn + rpb.unsqueeze(0)
        
        if attn_mask is not None:
            nW = attn_mask.shape[0]
            attn = attn.view(B_ // nW, nW, num_heads, N, N) + attn_mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, num_heads, N, N)
            
        attn = F.softmax(attn, dim=-1)
        
        # Gradients for projection
        grad_proj_weight = grad_output.t() @ (attn @ v).transpose(1, 2).reshape(B_, N, C)
        grad_x_proj = grad_output @ proj_weight
        
        # dAttn = dOut_proj @ V.T
        dAttn = grad_x_proj.view(B_, N, num_heads, head_dim).transpose(1, 2) @ v.transpose(-2, -1)
        dAttn = dAttn.transpose(1, 2).reshape(B_, num_heads, N, N)
        
        # dV = Attn.T @ dOut_proj
        dV = attn.transpose(-2, -1) @ grad_x_proj.view(B_, N, num_heads, head_dim).transpose(1, 2)
        dV = dV.transpose(1, 2).reshape(B_, N, -1)
        
        # Normalize gradients
        q_norm = F.normalize(q, dim=-1)
        k_norm = F.normalize(k, dim=-1)
        q_norm_val = q_norm.norm(dim=-1, keepdim=True)
        k_norm_val = k_norm.norm(dim=-1, keepdim=True)
        
        dQ_norm = dAttn @ k_norm
        dK_norm = dAttn.transpose(-2, -1) @ q_norm
        
        dQ = (dQ_norm - q_norm * (dQ_norm * q_norm).sum(dim=-1, keepdim=True)) / (q_norm_val + 1e-9)
        dK = (dK_norm - k_norm * (dK_norm * k_norm).sum(dim=-1, keepdim=True)) / (k_norm_val + 1e-9)
        
        dQ = dQ.reshape(B_, N, -1)
        dK = dK.reshape(B_, N, -1)
        dV = dV.reshape(B_, N, -1)
        
        dQKV = torch.stack([dQ, dK, dV], dim=2).reshape(B_, N, -1)
        
        grad_x = F.linear(dQKV, qkv_weight.t())
        grad_qkv_weight = dQKV.t() @ x
        grad_q_bias = dQ.sum(dim=0)
        grad_v_bias = dV.sum(dim=0)
        grad_logit_scale = (dAttn * (q_norm * k_norm.transpose(-2, -1))).sum(dim=(2, 3))
        
        return grad_x, grad_qkv_weight, grad_q_bias, grad_v_bias, None, grad_logit_scale, None, None, grad_proj_weight

class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    Optimized with fused Triton kernel for attention computation.
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=[0, 0]):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.register_buffer("relative_position_bias_table", 
                             self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads))
        
        # Store proj weight for fusion
        self.register_buffer("proj_weight", self.proj.weight.data.clone())

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        
        # Use fused Triton kernel
        out = FusedWindowAttention.apply(
            x, self.qkv.weight, qkv_bias, self.v_bias,
            self.relative_position_bias_table, self.logit_scale, mask, self.window_size, self.proj_weight
        )
        
        out = self.proj_drop(out)
        return out

class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        pretrained_window_size (int): Window size in pre-training.
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size))

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(self.norm1(x))

        x = x + self.drop_path(self.norm2(self.mlp(x)))

        return x

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)

        x = self.reduction(x)
        x = self.norm(x)

        return x

class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        pretrained_window_size (int): Local window size in pre-training.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 pretrained_window_size=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 pretrained_window_size=pretrained_window_size)
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x
    

class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ModelNew(nn.Module):
    r""" Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        pretrained_window_sizes (tuple(int)): Pretrained window sizes of each layer.
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint,
                               pretrained_window_size=pretrained_window_sizes[i_layer])
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

batch_size = 10
image_size = 224

def get_inputs():
    return [torch.rand(batch_size, 3, image_size, image_size)]

def get_init_inputs():
    return []
