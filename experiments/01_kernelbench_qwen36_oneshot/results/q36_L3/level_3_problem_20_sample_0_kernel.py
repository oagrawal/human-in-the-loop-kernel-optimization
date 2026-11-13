import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_bn_act_kernel(const float* input, const float* weight, const float* bn_weight, const float* bn_bias, const float* bn_running_mean, const float* bn_running_var, float* output,
                                   int batch, int in_channels, int out_channels, int in_h, int in_w, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int groups, int act_type) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = (in_h + 2 * pad_h - kernel_h) / stride_h + 1;
    int w_out = (in_w + 2 * pad_w - kernel_w) / stride_w + 1;
    int total_elements = batch * out_channels * h_out * w_out;

    if (idx >= total_elements) return;

    int b = idx / (out_channels * h_out * w_out);
    int rem = idx % (out_channels * h_out * w_out);
    int c_out = rem / (h_out * w_out);
    rem = rem % (h_out * w_out);
    int h_out_idx = rem / w_out;
    int w_out_idx = rem % w_out;

    float sum = 0.0f;
    int in_c_per_group = in_channels / groups;
    int out_c_per_group = out_channels / groups;
    int g = c_out / out_c_per_group;
    int local_c_out = c_out % out_c_per_group;
    int c_in = g * in_c_per_group + local_c_out;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_out_idx * stride_h - pad_h + kh;
            int w_in = w_out_idx * stride_w - pad_w + kw;
            if (h_in >= 0 && h_in < in_h && w_in >= 0 && w_in < in_w) {
                int input_idx = ((b * in_channels + c_in) * in_h + h_in) * in_w + w_in;
                int weight_idx = ((c_out * in_c_per_group + local_c_out) * kernel_h + kh) * kernel_w + kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    float var = bn_running_var[c_out] + 1e-5f;
    float inv_std = rsqrtf(var);
    float val = (sum - bn_running_mean[c_out]) * inv_std * bn_weight[c_out] + bn_bias[c_out];

    if (act_type == 1) { // ReLU6
        if (val > 6.0f) val = 6.0f;
        if (val < 0.0f) val = 0.0f;
    }

    output[idx] = val;
}

torch::Tensor conv_bn_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean, torch::Tensor bn_running_var, int stride, int padding, int groups, int act_type) {
    int batch = input.size(0);
    int in_c = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    int out_c = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int pad_h = padding;
    int pad_w = padding;
    int stride_h = stride;
    int stride_w = stride;

    int h_out = (in_h + 2 * pad_h - kernel_h) / stride_h + 1;
    int w_out = (in_w + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::zeros({batch, out_c, h_out, w_out}, input.options());

    const int block_size = 256;
    int total_elements = batch * out_c * h_out * w_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_bn_act_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(),
        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(), bn_running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        batch, in_c, out_c, in_h, in_w, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w, groups, act_type
    );

    return output;
}
"""

cpp_source = "torch::Tensor conv_bn_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean, torch::Tensor bn_running_var, int stride, int padding, int groups, int act_type);"

fused_ops = load_inline(
    name="fused_conv_bn_act",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_bn_act_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class FusedBlock(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, conv_op):
        super().__init__()
        self.conv_op = conv_op
        self.stride = stride
        self.expand_ratio = expand_ratio
        self.is_depthwise = (expand_ratio == 1)
        self.groups = inp if self.is_depthwise else 1
        hidden_dim = int(inp * expand_ratio)

        self.exp_w = nn.Parameter(torch.empty(hidden_dim, inp, 1, 1))
        self.exp_bn_w = nn.Parameter(torch.ones(hidden_dim), requires_grad=False)
        self.exp_bn_b = nn.Parameter(torch.zeros(hidden_dim), requires_grad=False)
        self.exp_bn_rm = nn.Parameter(torch.zeros(hidden_dim), requires_grad=False)
        self.exp_bn_rv = nn.Parameter(torch.ones(hidden_dim), requires_grad=False)

        self.dw_w = nn.Parameter(torch.empty(hidden_dim, 1, 3, 3))
        self.dw_bn_w = nn.Parameter(torch.ones(hidden_dim), requires_grad=False)
        self.dw_bn_b = nn.Parameter(torch.zeros(hidden_dim), requires_grad=False)
        self.dw_bn_rm = nn.Parameter(torch.zeros(hidden_dim), requires_grad=False)
        self.dw_bn_rv = nn.Parameter(torch.ones(hidden_dim), requires_grad=False)

        self.proj_w = nn.Parameter(torch.empty(oup, hidden_dim, 1, 1))
        self.proj_bn_w = nn.Parameter(torch.ones(oup), requires_grad=False)
        self.proj_bn_b = nn.Parameter(torch.zeros(oup), requires_grad=False)
        self.proj_bn_rm = nn.Parameter(torch.zeros(oup), requires_grad=False)
        self.proj_bn_rv = nn.Parameter(torch.ones(oup), requires_grad=False)

    def forward(self, x):
        if self.expand_ratio != 1:
            x = self.conv_op.conv_bn_act_cuda(x, self.exp_w, self.exp_bn_w, self.exp_bn_b, self.exp_bn_rm, self.exp_bn_rv, 1, 0, 1, 1)
        x = self.conv_op.conv_bn_act_cuda(x, self.dw_w, self.dw_bn_w, self.dw_bn_b, self.dw_bn_rm, self.dw_bn_rv, self.stride, 1, self.groups, 1)
        x = self.conv_op.conv_bn_act_cuda(x, self.proj_w, self.proj_bn_w, self.proj_bn_b, self.proj_bn_rm, self.proj_bn_rv, 1, 0, 1, 0)
        return x

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.num_classes = num_classes
        self.conv_op = fused_ops

        def _make_divisible(v, divisor, min_value=None):
            if min_value is None: min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v: new_v += divisor
            return new_v

        self._make_divisible = _make_divisible
        input_channel = 32
        last_channel = 1280
        self.inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        # Initial layer
        self.init_w = nn.Parameter(torch.empty(input_channel, 3, 3, 3))
        self.init_bn_w = nn.Parameter(torch.ones(input_channel), requires_grad=False)
        self.init_bn_b = nn.Parameter(torch.zeros(input_channel), requires_grad=False)
        self.init_bn_rm = nn.Parameter(torch.zeros(input_channel), requires_grad=False)
        self.init_bn_rv = nn.Parameter(torch.ones(input_channel), requires_grad=False)

        # Building inverted residual blocks
        self.features = nn.ModuleList()
        for t, c, n, s in self.inverted_residual_setting:
            output_channel = _make_divisible(c, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                self.features.append(FusedBlock(input_channel, output_channel, stride, t, self.conv_op))
                input_channel = output_channel

        # Final layer
        self.final_w = nn.Parameter(torch.empty(last_channel, input_channel, 1, 1))
        self.final_bn_w = nn.Parameter(torch.ones(last_channel), requires_grad=False)
        self.final_bn_b = nn.Parameter(torch.zeros(last_channel), requires_grad=False)
        self.final_bn_rm = nn.Parameter(torch.zeros(last_channel), requires_grad=False)
        self.final_bn_rv = nn.Parameter(torch.ones(last_channel), requires_grad=False)

        self.classifier = nn.Linear(last_channel, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.init_w, mode='fan_out')
        nn.init.kaiming_normal_(self.final_w, mode='fan_out')
        for m in self.features:
            nn.init.kaiming_normal_(m.exp_w, mode='fan_out')
            nn.init.kaiming_normal_(m.dw_w, mode='fan_out')
            nn.init.kaiming_normal_(m.proj_w, mode='fan_out')
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        x = self.conv_op.conv_bn_act_cuda(x, self.init_w, self.init_bn_w, self.init_bn_b, self.init_bn_rm, self.init_bn_rv, 2, 1, 1, 1)

        input_channel = 32
        idx = 0
        for t, c, n, s in self.inverted_residual_setting:
            output_channel = self._make_divisible(c, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                layer = self.features[idx]
                idx += 1
                use_res = (stride == 1 and input_channel == output_channel)
                if use_res:
                    residual = x
                x = layer(x)
                if use_res:
                    x = x + residual
                input_channel = output_channel

        x = self.conv_op.conv_bn_act_cuda(x, self.final_w, self.final_bn_w, self.final_bn_b, self.final_bn_rm, self.final_bn_rv, 1, 0, 1, 1)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x