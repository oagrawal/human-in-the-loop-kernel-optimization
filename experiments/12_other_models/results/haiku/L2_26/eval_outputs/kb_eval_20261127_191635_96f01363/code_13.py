import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue: reads the NDHWC (channels-last) conv output, transposes each
# 32x32 (spatial x channel) tile through shared memory, and writes NCDHW output.
# Computes t = conv + bias[c] + add; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# Memory accesses are vectorized to 16-byte float4 loads/stores.
# The output is written into a caller-provided (contiguous NCDHW) view, so chunked
# callers can write directly into slices of the full output tensor.
epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float hs_mul_epi(float conv, float b, float a) {
    float t = conv + b + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// grid = (ceil(S/32), C/32, N), block = (32, 8) = 256 threads, S = D*H*W
__global__ void nhwc_to_nchw_epi_vec_kernel(const float* __restrict__ conv_nd,  // NDHWC
                                            const float* __restrict__ bias,
                                            const float* __restrict__ add,      // NCDHW
                                            float* __restrict__ out,            // NCDHW
                                            int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [spatial][channel], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tid = threadIdx.y * 32 + threadIdx.x;

    // ---- Vectorized load: NDHWC is channel-contiguous ----
    // 256 threads -> 32 spatial rows x 8 channel quads (one float4 each)
    {
        const int cq = tid & 7;
        const int sr = tid >> 3;
        const int64_t s = s0 + sr;
        if (s < S) {
            const float4 v = *reinterpret_cast<const float4*>(
                conv_nd + (n * S + s) * C + c0 + 4 * cq);
            tile[sr][4 * cq + 0] = v.x;
            tile[sr][4 * cq + 1] = v.y;
            tile[sr][4 * cq + 2] = v.z;
            tile[sr][4 * cq + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- Vectorized store: NCDHW is spatial-contiguous ----
    // 256 threads -> 32 channels x 8 spatial quads (one float4 each)
    {
        const int sq = tid & 7;
        const int c  = tid >> 3;
        const int64_t cg = c0 + c;
        const int64_t s  = s0 + 4 * sq;
        if (s < S) {
            const float b = __ldg(bias + cg);
            const int64_t idx = (n * C + cg) * S + s;
            const float4 a = *reinterpret_cast<const float4*>(add + idx);

            float4 o;
            o.x = hs_mul_epi(tile[4 * sq + 0][c], b, a.x);
            o.y = hs_mul_epi(tile[4 * sq + 1][c], b, a.y);
            o.z = hs_mul_epi(tile[4 * sq + 2][c], b, a.z);
            o.w = hs_mul_epi(tile[4 * sq + 3][c], b, a.w);

            *reinterpret_cast<float4*>(out + idx) = o;
        }
    }
}

// Writes into a preallocated contiguous NCDHW output view `out`.
torch::Tensor fused_epi_out_cuda(torch::Tensor conv, torch::Tensor add,
                                 torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5,
                "conv, add and out must be 5D");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch (conv vs add)");
    TORCH_CHECK(out.sizes() == conv.sizes(), "shape mismatch (out vs conv)");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d contiguous (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t D = conv.size(2);
    const int64_t H = conv.size(3);
    const int64_t W = conv.size(4);
    const int64_t S = D * H * W;
    TORCH_CHECK(C % 32 == 0, "C_out must be a multiple of 32 for the tiled float4 epilogue");
    TORCH_CHECK(S % 4 == 0, "D*H*W must be a multiple of 4 for float4 accesses");
    TORCH_CHECK(bias.numel() == C, "bias must have C_out elements");

    dim3 block(32, 8);
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)(C / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    nhwc_to_nchw_epi_vec_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        C, S);

    return out;
}
"""

epi_cpp_src = (
    "torch::Tensor fused_epi_out_cuda(torch::Tensor conv, torch::Tensor add, "
    "torch::Tensor bias, torch::Tensor out);"
)

fused_ext = load_inline(
    name="fused_nhwc_epi_chunk_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["fused_epi_out_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

CHUNK = 2


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed in batch chunks of CHUNK samples. Each chunk's NDHWC
    conv output (~16.8 MB) stays L2-resident and is consumed immediately by the fused
    shared-memory-transpose epilogue (t = conv + bias + add -> t * hardswish(t)),
    which writes directly into the matching slice of the contiguous NCDHW output.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        add_c = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        w = self.conv_transpose.weight
        out = torch.empty_like(add_c)  # contiguous NCDHW

        for n0 in range(0, x.size(0), CHUNK):
            conv = F.conv_transpose3d(x_cl[n0:n0 + CHUNK], w, None,
                                      self.conv_transpose.stride,
                                      self.conv_transpose.padding,
                                      self.conv_transpose.output_padding)
            conv = conv.contiguous(memory_format=torch.channels_last_3d)
            fused_ext.fused_epi_out_cuda(conv,
                                         add_c[n0:n0 + CHUNK],
                                         bias,
                                         out[n0:n0 + CHUNK])
        return out


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)


def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
