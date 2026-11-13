import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

custom_ops_cuda = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_bn_relu_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                    const float* __restrict__ bn_gamma, const float* __restrict__ bn_beta,
                                    float* __restrict__ output,
                                    int batch_size, int in_channels, int in_height, int in_width,
                                    int out_channels, int kernel_size, int stride, int padding,
                                    int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * out_h * out_w;
    if (idx >= total_elements) return;

    int w = idx % out_w;
    int h = (idx / out_w) % out_h;
    int c_out = (idx / (out_w * out_h)) % out_channels;
    int n = idx / (out_channels * out_h * out_w);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kernel_size * kernel_size; ++k) {
        int ky = k / kernel_size;
        int kx = k % kernel_size;
        int y = h * stride + ky - padding;
        int x = w * stride + kx - padding;
        if (y >= 0 && y < in_height && x >= 0 && x < in_width) {
            float val = 0.0f;
            for (int c_in = 0; c_in < in_channels; ++c_in) {
                int in_idx = n * in_channels * in_height * in_width +
                             c_in * in_height * in_width +
                             y * in_width + x;
                int w_idx = c_out * in_channels * kernel_size * kernel_size +
                            c_in * kernel_size * kernel_size +
                            k;
                val += input[in_idx] * weight[w_idx];
            }
            sum += val;
        }
    }

    float normalized = sum * bn_gamma[c_out] + bn_beta[c_out];
    output[idx] = fmaxf(0.0f, normalized);
}

__global__ void depthwise_conv_bn_relu_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                              const float* __restrict__ bn_gamma, const float* __restrict__ bn_beta,
                                              float* __restrict__ output,
                                              int batch_size, int channels, int in_height, int in_width,
                                              int kernel_size, int stride, int padding,
                                              int out_h, int out_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * out_h * out_w;
    if (idx >= total_elements) return;

    int w = idx % out_w;
    int h = (idx / out_w) % out_h;
    int c = (idx / (out_w * out_h)) % channels;
    int n = idx / (channels * out_h * out_w);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kernel_size * kernel_size; ++k) {
        int ky = k / kernel_size;
        int kx = k % kernel_size;
        int y = h * stride + ky - padding;
        int x = w * stride + kx - padding;
        if (y >= 0 && y < in_height && x >= 0 && x < in_width) {
            int in_idx = n * channels * in_height * in_width +
                         c * in_height * in_width +
                         y * in_width + x;
            int w_idx = c * kernel_size * kernel_size + k;
            sum += input[in_idx] * weight[w_idx];
        }
    }

    float normalized = sum * bn_gamma[c] + bn_beta[c];
    output[idx] = fmaxf(0.0f, normalized);
}

torch::Tensor conv_bn_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor fg, torch::Tensor fb,
                                int in_c, int out_c, int stride, int padding, int kernel_size, int out_h, int out_w) {
    int batch_size = x.size(0);
    auto out = torch::empty({batch_size, out_c, out_h, out_w}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * out_c * out_h * out_w;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(),
        fg.data_ptr<float>(), fb.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, in_c, x.size(2), x.size(3),
        out_c, kernel_size, stride, padding, out_h, out_w
    );
    return out;
}

torch::Tensor depthwise_conv_bn_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor fg, torch::Tensor fb,
                                          int channels, int stride, int padding, int kernel_size, int out_h, int out_w) {
    int batch_size = x.size(0);
    auto out = torch::empty({batch_size, channels, out_h, out_w}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * channels * out_h * out_w;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    depthwise_conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(),
        fg.data_ptr<float>(), fb.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, channels, x.size(2), x.size(3),
        kernel_size, stride, padding, out_h, out_w
    );
    return out;
}
"""

custom_ops_cpp = (
    "torch::Tensor conv_bn_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor fg, torch::Tensor fb,"
    "                                  int in_c, int out_c, int stride, int padding, int kernel_size, int out_h, int out_w);"
    "torch::Tensor depthwise_conv_bn_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor fg, torch::Tensor fb,"
    "                                          int channels, int stride, int padding, int kernel_size, int out_h, int out_w);"
)

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=custom_ops_cpp,
    cuda_sources=custom_ops_cuda,
    functions=["conv_bn_relu_cuda", "depthwise_conv_bn_relu_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O3"],
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.alpha = alpha
        self.layer_configs = []

        def add_conv_bn(inp, oup, stride):
            conv = nn.Conv2d(inp, oup, 3, stride, 1, bias=False)
            bn = nn.BatchNorm2d(oup)
            w = conv.weight.data.cpu()
            gamma = bn.weight.data.cpu()
            beta = bn.bias.data.cpu()
            mean = bn.running_mean.data.cpu()
            var = bn.running_var.data.cpu()
            eps = 1e-5
            fg = gamma / torch.sqrt(var + eps)
            fb = beta - mean * fg
            self.layer_configs.append({
                'type': 'conv', 'in_c': inp, 'out_c': oup, 'stride': stride, 'pad': 1, 'k': 3,
                'w': w.contiguous(), 'fg': fg.contiguous(), 'fb': fb.contiguous()
            })

        def add_conv_dw(inp, oup, stride):
            conv1 = nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False)
            bn1 = nn.BatchNorm2d(inp)
            w1 = conv1.weight.data.cpu()
            gamma1 = bn1.weight.data.cpu()
            beta1 = bn1.bias.data.cpu()
            mean1 = bn1.running_mean.data.cpu()
            var1 = bn1.running_var.data.cpu()
            fg1 = gamma1 / torch.sqrt(var1 + 1e-5)
            fb1 = beta1 - mean1 * fg1

            conv2 = nn.Conv2d(inp, oup, 1, 1, 0, bias=False)
            bn2 = nn.BatchNorm2d(oup)
            w2 = conv2.weight.data.cpu()
            gamma2 = bn2.weight.data.cpu()
            beta2 = bn2.bias.data.cpu()
            mean2 = bn2.running_mean.data.cpu()
            var2 = bn2.running_var.data.cpu()
            fg2 = gamma2 / torch.sqrt(var2 + 1e-5)
            fb2 = beta2 - mean2 * fg2

            self.layer_configs.append({
                'type': 'dw',
                'dw': {'in_c': inp, 'out_c': inp, 'stride': stride, 'pad': 1, 'k': 3, 'w': w1.contiguous(), 'fg': fg1.contiguous(), 'fb': fb1.contiguous()},
                'pw': {'in_c': inp, 'out_c': oup, 'stride': 1, 'pad': 0, 'k': 1, 'w': w2.contiguous(), 'fg': fg2.contiguous(), 'fb': fb2.contiguous()}
            })

        a = self.alpha
        add_conv_bn(input_channels, int(32 * a), 2)
        add_conv_dw(int(32 * a), int(64 * a), 1)
        add_conv_dw(int(64 * a), int(128 * a), 2)
        add_conv_dw(int(128 * a), int(128 * a), 1)
        add_conv_dw(int(128 * a), int(256 * a), 2)
        add_conv_dw(int(256 * a), int(256 * a), 1)
        add_conv_dw(int(256 * a), int(512 * a), 2)
        add_conv_dw(int(512 * a), int(512 * a), 1)
        add_conv_dw(int(512 * a), int(512 * a), 1)
        add_conv_dw(int(512 * a), int(512 * a), 1)
        add_conv_dw(int(512 * a), int(512 * a), 1)
        add_conv_dw(int(512 * a), int(512 * a), 1)
        add_conv_dw(int(512 * a), int(1024 * a), 2)
        add_conv_dw(int(1024 * a), int(1024 * a), 1)

        self.fc = nn.Linear(int(1024 * a), num_classes)

    def forward(self, x):
        x = x.contiguous()
        for cfg in self.layer_configs:
            if cfg['type'] == 'conv':
                oh = (x.size(2) + 2*cfg['pad'] - cfg['k']) // cfg['stride'] + 1
                ow = (x.size(3) + 2*cfg['pad'] - cfg['k']) // cfg['stride'] + 1
                x = custom_ops.conv_bn_relu_cuda(x, cfg['w'].cuda(), cfg['fg'].cuda(), cfg['fb'].cuda(),
                                                 cfg['in_c'], cfg['out_c'], cfg['stride'], cfg['pad'], cfg['k'], oh, ow)
            elif cfg['type'] == 'dw':
                oh1 = (x.size(2) + 2*cfg['dw']['pad'] - cfg['dw']['k']) // cfg['dw']['stride'] + 1
                ow1 = (x.size(3) + 2*cfg['dw']['pad'] - cfg['dw']['k']) // cfg['dw']['stride'] + 1
                x = custom_ops.depthwise_conv_bn_relu_cuda(x, cfg['dw']['w'].cuda(), cfg['dw']['fg'].cuda(), cfg['dw']['fb'].cuda(),
                                                           cfg['dw']['in_c'], cfg['dw']['stride'], cfg['dw']['pad'], cfg['dw']['k'], oh1, ow1)
                oh2 = (x.size(2) + 2*cfg['pw']['pad'] - cfg['pw']['k']) // cfg['pw']['stride'] + 1
                ow2 = (x.size(3) + 2*cfg['pw']['pad'] - cfg['pw']['k']) // cfg['pw']['stride'] + 1
                x = custom_ops.conv_bn_relu_cuda(x, cfg['pw']['w'].cuda(), cfg['pw']['fg'].cuda(), cfg['pw']['fb'].cuda(),
                                                 cfg['pw']['in_c'], cfg['pw']['out_c'], cfg['pw']['stride'], cfg['pw']['pad'], cfg['pw']['k'], oh2, ow2)
        x = F.avg_pool2d(x, 7)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x