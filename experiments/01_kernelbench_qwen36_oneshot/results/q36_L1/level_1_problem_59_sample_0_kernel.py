#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void conv2d_kernel(const float* x, const float* w, const float* b, float* y,
                              int N, int C_in, int C_out, int H, int W, int k_size, int stride, int pad, 
                              int dilation, int H_out, int W_out, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int w_idx = idx;
    int w_out = w_idx % W_out;
    w_idx /= W_out;
    int h_out = w_idx % H_out;
    w_idx /= H_out;
    int c_out = w_idx % C_out;
    int n = w_idx / C_out;

    float sum = 0.0f;
    if (b != nullptr) {
        sum = b[c_out];
    }

    int C_in_group = C_in / groups;
    int C_out_group = C_out / groups;
    int group = c_out / C_out_group;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        if (c_in / C_in_group != group) continue;
        
        for (int kh = 0; kh < k_size; ++kh) {
            for (int kw = 0; kw < k_size; ++kw) {
                int h_in = h_out * stride - pad + kh * dilation;
                int w_in = w_out * stride - pad + kw * dilation;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int x_idx = ((n * C_in) + c_in) * H * W + h_in * W + w_in;
                    int w_idx_local = ((c_out * C_in) + c_in) * k_size * k_size + kh * k_size + kw;
                    sum += x[x_idx] * w[w_idx_local];
                }
            }
        }
    }
    y[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, c10::optional<at::Tensor> b, int k_size, int stride, int pad, int dilation, int groups) {
    auto device = x.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index());
    
    // Reshape inputs to 4D for the kernel: (N, C_in, H, W) and (C_out, C_in, k, k)
    // x: (B, C_in, H, W, D) -> (B*D, C_in, H, W)
    // w: (C_out, C_in, k, k, 1) -> (C_out, C_in, k, k)
    auto x_flat = x.contiguous().view({x.size(0) * x.size(4), x.size(1), x.size(2), x.size(3)});
    auto w_flat = w.contiguous().view({w.size(0), w.size(1), w.size(2), w.size(3)});
    
    int N = x_flat.size(0);
    int C_in = x_flat.size(1);
    int H = x_flat.size(2);
    int W = x_flat.size(3);
    int C_out = w_flat.size(0);
    
    int H_out = (H + 2 * pad - k_size) / stride + 1;
    int W_out = (W + 2 * pad - k_size) / stride + 1;
    
    auto y_flat = torch::empty({N, C_out, H_out, W_out}, x.options());
    auto y = y_flat.view({x.size(0), C_out, H_out, W_out, x.size(4)});
    
    int total_elements = N * C_out * H_out * W_out;
    if (total_elements == 0) return y;
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    const float* b_ptr = b.has_value() && b.value().numel() > 0 ? b.value().data_ptr<float>() : nullptr;
    
    conv2d_kernel<<<grid_size, block_size, 0, stream.stream>>>(
        x_flat.data_ptr<float>(), w_flat.data_ptr<float>(), b_ptr, y_flat.data_ptr<float>(),
        N, C_in, C_out, H, W, k_size, stride, pad, dilation, H_out, W_out, groups
    );
    
    return y;
}

// Compile the inline CUDA code
custom_conv3d = load_inline(
    name="custom_conv3d",
    cpp_sources="torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, c10::optional<at::Tensor> b, int k_size, int stride, int pad, int dilation, int groups);",
    cuda_sources=custom_conv3d_source,
    functions=["conv2d_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
);

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        # Initialize weights and bias manually to match nn.Conv3d behavior
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size, 1))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return custom_conv3d.conv2d_cuda(x, self.weight, self.bias, self.kernel_size, self.stride, self.padding, self.dilation, self.groups)