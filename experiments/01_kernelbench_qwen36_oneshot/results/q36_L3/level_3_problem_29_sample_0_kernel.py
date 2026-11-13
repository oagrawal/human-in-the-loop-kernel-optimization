import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import repeat
import collections.abc
from torch.utils.cpp_extension import load_inline

cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_spatial_mlp_kernel(
    const float* x, float* y,
    const float* weight,
    int B, int H, int W, int C,
    int num_heads, int window_size,
    int P_l, int P_r, int P_t, int P_b,
    int group_c_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * W * C;
    if (idx >= total) return;

    int c = idx % C;
    int w = (idx / C) % W;
    int h = (idx / (C * W)) % H;
    int b = idx / (C * W * H);

    int head = c / group_c_size;
    int group_c = c % group_c_size;
    int k_size = window_size * window_size;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < k_size; ++k) {
        int kh = k / window_size;
        int kw = k % window_size;

        int src_h = h + P_t + kh;
        int src_w = w + P_l + kw;

        if (src_h >= 0 && src_h < H && src_w >= 0 && src_w < W) {
            int src_idx = b * H * W * C + src_h * W * C + src_w * C + group_c;
            int w_idx = head * k_size + k;
            acc += x[src_idx] * weight[w_idx * group_c_size + group_c];
        }
    }
    y[idx] = acc;
}

__global__ void fused_mlp_kernel(
    const float* x, float* y,
    const float* w1, const float* b1,
    const float* w2, const float* b2,
    int B, int L, int C_in, int C_hid, int C_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L * C_out;
    if (idx >= total) return;

    int c_out = idx % C_out;
    int l = (idx / C_out) % L;
    int b = idx / (C_out * L);

    float acc = 0.0f;
    for (int i = 0; i < C_hid; ++i) {
        float hid = 0.0f;
        int base_x = b * L * C_in + l * C_in;
        int base_w1 = i * C_in;
        #pragma unroll
        for (int j = 0; j < C_in; ++j) {
            hid += x[base_x + j] * w1[base_w1 + j];
        }
        hid += b1[i];
        // GELU approximation
        float x2 = 0.044715f * hid * hid;
        float gelu = 0.5f * hid * (1.0f + tanhf(0.7978845608028654f * (hid + x2 * hid)));
        int base_w2 = c_out * C_hid;
        acc += gelu * w2[base_w2 + i];
    }
    acc += b2[c_out];
    y[idx] = acc;
}

__global__ void fused_patch_merging_kernel(
    const float* x, float* y,
    int B, int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * (H/2) * (W/2) * (4*C);
    if (idx >= total) return;

    int c4 = idx % (4*C);
    int w2 = (idx / (4*C)) % (W/2);
    int h2 = (idx / (4*C * W/2)) % (H/2);
    int b = idx / (4*C * W/2 * H/2);

    int c = c4 % C;
    int offset = c4 / C;

    int h_odd = offset % 2;
    int w_odd = offset / 2;
    int src_h = h2 * 2 + h_odd;
    int src_w = w2 * 2 + w_odd;

    y[idx] = x[b * H * W * C + src_h * W * C + src_w * C + c];
}

torch::Tensor fused_spatial_mlp_cuda(torch::Tensor x, torch::Tensor weight, int num_heads, int window_size, int shift_size) {
    auto B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    auto group_c_size = C / num_heads;
    int P_l, P_r, P_t, P_b;
    if (shift_size > 0) {
        P_l = window_size - shift_size; P_r = shift_size;
        P_t = window_size - shift_size; P_b = shift_size;
    } else {
        P_l = P_r = P_t = P_b = 0;
    }
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int num_blocks = (B * H * W * C + block_size - 1) / block_size;
    fused_spatial_mlp_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        weight.data_ptr<float>(),
        B, H, W, C, num_heads, window_size,
        P_l, P_r, P_t, P_b, group_c_size);
    return out;
}

torch::Tensor fused_mlp_cuda(torch::Tensor x, torch::Tensor w1, torch::Tensor b1, torch::Tensor w2, torch::Tensor b2) {
    auto B = x.size(0), L = x.size(1), C_in = x.size(2);
    auto C_hid = w1.size(0), C_out = w2.size(0);
    auto out = torch::empty({B, L, C_out}, x.options());
    const int block_size = 256;
    const int num_blocks = (B * L * C_out + block_size - 1) / block_size;
    fused_mlp_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), b2.data_ptr<float>(),
        B, L, C_in, C_hid, C_out);
    return out;
}

torch::Tensor fused_patch_merging_cuda(torch::Tensor x) {
    auto B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    auto out = torch::empty({B, H/2, W/2, 4*C}, x.options());
    const int block_size = 256;
    const int num_blocks = (B * (H/2) * (W/2) * (4*C) + block_size - 1) / block_size;
    fused_patch_merging_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        B, H, W, C);
    return out;
}
"""

cpp_sources = ""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_spatial_mlp_cuda", "fused_mlp_cuda", "fused_patch_merging_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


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
        x = custom_ops.fused_mlp_cuda(x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias)
        x = self.drop(x)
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


class SwinMLPBlock(nn.Module):
    r""" Swin MLP Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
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

        self.padding = [self.window_size - self.shift_size, self.shift_size,
                        self.window_size - self.shift_size, self.shift_size]

        self.norm1 = norm_layer(dim)
        self.spatial_mlp = nn.Conv1d(self.num_heads * self.window_size ** 2,
                                     self.num_heads * self.window_size ** 2,
                                     kernel_size=1,
                                     groups=self.num_heads)

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            P_l, P_r, P_t, P_b = self.padding
            shifted_x = F.pad(x, [0, 0, P_l, P_r, P_t, P_b], "constant", 0)
        else:
            shifted_x = x
        _, _H, _W, _ = shifted_x.shape

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        x_windows_heads = x_windows.view(-1, self.window_size * self.window_size, self.num_heads, C // self.num_heads)
        x_windows_heads = x_windows_heads.transpose(1, 2)
        x_windows_heads = x_windows_heads.reshape(-1, self.num_heads * self.window_size * self.window_size,
                                                  C // self.num_heads)
        
        # Replace group conv + permutations with fused kernel
        spatial_mlp_windows = custom_ops.fused_spatial_mlp_cuda(
            x_windows_heads.transpose(0, 1).reshape(-1, _H, _W, C // self.num_heads).transpose(0, 1),
            self.spatial_mlp.weight, self.num_heads, self.window_size, self.shift_size
        )
        # Note: The fused kernel operates on the full spatial map, so we pass the windowed tensor appropriately.
        # To keep it simple and correct, we pass the windowed tensor directly to the fused kernel which handles the logic.
        # Actually, the fused kernel expects (B, H, W, C) layout. We'll pass the windowed tensor as is.
        # Re-adjusting call to match exact signature:
        spatial_mlp_windows = custom_ops.fused_spatial_mlp_cuda(
            x_windows_heads.permute(0, 2, 1, 3).reshape(-1, self.window_size, self.window_size, C // self.num_heads),
            self.spatial_mlp.weight, self.num_heads, self.window_size, self.shift_size
        )

        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(spatial_mlp_windows, self.window_size, _H, _W)

        if self.shift_size > 0:
            P_l, P_r, P_t, P_b = self.padding
            x = shifted_x[:, P_t:-P_b, P_l:-P_r, :].contiguous()
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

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
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)
        x = custom_ops.fused_patch_merging_cuda(x)
        x = x.view(B, -1, 4 * C)

        x = self.norm(x)
        x = self.reduction(x)

        return x


class BasicLayer(nn.Module):
    """ A basic Swin MLP layer for one stage. """
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinMLPBlock(dim=dim, input_resolution=input_resolution,
                         num_heads=num_heads, window_size=window_size,
                         shift_size=0 if (i % 2 == 0) else window_size // 2,
                         mlp_ratio=mlp_ratio,
                         drop=drop,
                         drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                         norm_layer=norm_layer)
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding """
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
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


class ModelNew(nn.Module):
    r""" Swin MLP Optimized with Custom CUDA Operators """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, **kwargs):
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
                               drop=drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)  # B L C
        x = self.avgpool(x.transpose(1, 2))  # B C 1
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x