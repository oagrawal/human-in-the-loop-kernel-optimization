import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define IDX_BCLHP(b,c,l,h,p, C, L, H, P) ((b)*(C)*(L)*(H)*(P) + (c)*(L)*(H)*(P) + (l)*(H)*(P) + (h)*(P) + (p))
#define IDX_BCHPN(b,c,h,n, C, H, N) ((b)*(C)*(H)*(N) + (c)*(H)*(N) + (h)*(N) + (n))
#define IDX_BCLHN(b,c,l,h,n, C, L, H, N) ((b)*(C)*(L)*(H)*(N) + (c)*(L)*(H)*(N) + (l)*(H)*(N) + (h)*(N) + (n))
#define IDX_BCSP(b,c,s,h,p, C, L, H, P) ((b)*(C)*(L)*(H)*(P) + (c)*(L)*(H)*(P) + (s)*(H)*(P) + (h)*(P) + (p))
#define IDX_BCSP_B(b,c,s,h,n, C, L, H, N) ((b)*(C)*(L)*(H)*(N) + (c)*(L)*(H)*(N) + (s)*(H)*(N) + (h)*(N) + (n))
#define IDX_CLH(b,c,l,h, C, L, H) ((b)*(C)*(L)*(H) + (c)*(L)*(H) + (l)*(H) + (h))
#define IDX_BCH(b,c,h, D1, H) ((b)*(D1)*(H) + (c)*(H) + (h))

__global__ void cumsum_kernel(const float* __restrict__ in, float* __restrict__ out, int B, int C, int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * L * H;
    if (idx >= total) return;

    int temp = idx;
    int h = temp % H; temp /= H;
    int l = temp % L; temp /= L;
    int c = temp % C; temp /= C;
    int b = temp;

    float sum = 0.0f;
    for (int k = 0; k <= l; ++k) {
        sum += in[b*(C*L*H) + c*(L*H) + k*H + h];
    }
    out[idx] = sum;
}

__global__ void kernel_diag(
    const float* __restrict__ X,
    const float* __restrict__ A_cumsum,
    const float* __restrict__ B_t,
    const float* __restrict__ C_t,
    float* __restrict__ Y_diag,
    int B, int C, int L, int H, int P, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * L * H * P;
    if (idx >= total) return;

    int temp = idx;
    int p = temp % P; temp /= P;
    int h = temp % H; temp /= H;
    int l = temp % L; temp /= L;
    int c = temp % C; temp /= C;
    int b = temp;

    float y_val = 0.0f;
    float cumsum_l = A_cumsum[IDX_CLH(b,c,l,h,C,L,H)];

    for (int s = 0; s < C; ++s) {
        float L_val = 0.0f;
        if (l >= s) {
            float cumsum_s = A_cumsum[IDX_CLH(b,c,s,h,C,L,H)];
            L_val = expf(cumsum_l - cumsum_s);
        }
        if (L_val <= 0.0f) continue;

        float sum_n = 0.0f;
        int idx_X = IDX_BCSP(b,c,s,h,p,C,L,H,P);
        for (int n = 0; n < N; ++n) {
            sum_n += C_t[IDX_BCLHN(b,c,l,h,n,C,L,H,N)] * B_t[IDX_BCSP_B(b,c,s,h,n,C,L,H,N)] * X[idx_X];
        }
        y_val += sum_n * L_val;
    }
    Y_diag[idx] = y_val;
}

__global__ void kernel_states(
    const float* __restrict__ X,
    const float* __restrict__ A_cumsum,
    const float* __restrict__ B_t,
    float* __restrict__ states,
    int B, int C, int L, int H, int P, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * H * N;
    if (idx >= total) return;

    int temp = idx;
    int n = temp % N; temp /= N;
    int h = temp % H; temp /= H;
    int c = temp % C; temp /= C;
    int b = temp;

    float st_val = 0.0f;
    float cumsum_last = A_cumsum[IDX_CLH(b,c,L-1,h,C,L,H)];

    for (int l = 0; l < L; ++l) {
        float cumsum_l = A_cumsum[IDX_CLH(b,c,l,h,C,L,H)];
        float decay = expf(cumsum_last - cumsum_l);
        for (int p = 0; p < P; ++p) {
            st_val += B_t[IDX_BCLHN(b,c,l,h,n,C,L,H,N)] * decay * X[IDX_BCSP(b,c,l,h,p,C,L,H,P)];
        }
    }
    states[idx] = st_val;
}

__global__ void kernel_recurrence(
    const float* __restrict__ states,
    const float* __restrict__ cumsum_acc,
    float* __restrict__ new_states,
    int B, int C_plus_1, int H, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C_plus_1 * H * N;
    if (idx >= total) return;

    int temp = idx;
    int n = temp % N; temp /= N;
    int h = temp % H; temp /= H;
    int z = temp % C_plus_1; temp /= C_plus_1;
    int b = temp;

    float ns_val = 0.0f;
    float cumsum_z = cumsum_acc[IDX_BCH(b,z,h,B,C_plus_1)];

    for (int c = 0; c <= z; ++c) {
        float L_val = expf(cumsum_z - cumsum_acc[IDX_BCH(b,c,h,B,C_plus_1)]);
        ns_val += L_val * states[IDX_BCHPN(b,c,h,n,C_plus_1,H,N)];
    }
    new_states[idx] = ns_val;
}

__global__ void kernel_offdiag(
    const float* __restrict__ C_t,
    const float* __restrict__ states,
    const float* __restrict__ A_cumsum,
    float* __restrict__ Y_off,
    int B, int C, int L, int H, int P, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * L * H * P;
    if (idx >= total) return;

    int temp = idx;
    int p = temp % P; temp /= P;
    int h = temp % H; temp /= H;
    int l = temp % L; temp /= L;
    int c = temp % C; temp /= C;
    int b = temp;

    float y_val = 0.0f;
    float state_decay = expf(A_cumsum[IDX_CLH(b,c,l,h,C,L,H)]);

    for (int n = 0; n < N; ++n) {
        y_val += C_t[IDX_BCLHN(b,c,l,h,n,C,L,H,N)] * states[IDX_BCHPN(b,c,h,n,C,H,N)] * state_decay;
    }
    Y_off[idx] = y_val;
}

torch::Tensor cumsum_cuda(torch::Tensor a, int B, int C, int L, int H) {
    auto out = torch::empty_like(a);
    int total = B * C * L * H;
    int block = 256;
    int grid = (total + block - 1) / block;
    cumsum_kernel<<<grid, block>>>(a.data_ptr<float>(), out.data_ptr<float>(), B, C, L, H);
    return out;
}

torch::Tensor diag_cuda(torch::Tensor X, torch::Tensor A_cumsum, torch::Tensor B_t, torch::Tensor C_t, int B, int C, int L, int H, int P, int N) {
    auto Y_diag = torch::zeros({B, C, L, H, P}, X.options());
    int total = B * C * L * H * P;
    int block = 256;
    int grid = (total + block - 1) / block;
    kernel_diag<<<grid, block>>>(X.data_ptr<float>(), A_cumsum.data_ptr<float>(), B_t.data_ptr<float>(), C_t.data_ptr<float>(), Y_diag.data_ptr<float>(), B, C, L, H, P, N);
    return Y_diag;
}

torch::Tensor states_cuda(torch::Tensor X, torch::Tensor A_cumsum, torch::Tensor B_t, int B, int C, int L, int H, int P, int N) {
    auto states = torch::zeros({B, C, H, N}, X.options());
    int total = B * C * H * N;
    int block = 256;
    int grid = (total + block - 1) / block;
    kernel_states<<<grid, block>>>(X.data_ptr<float>(), A_cumsum.data_ptr<float>(), B_t.data_ptr<float>(), states.data_ptr<float>(), B, C, L, H, P, N);
    return states;
}

torch::Tensor recurrence_cuda(torch::Tensor states, torch::Tensor cumsum_acc, int B, int C_plus_1, int H, int N) {
    auto new_states = torch::zeros({B, C_plus_1, H, N}, states.options());
    int total = B * C_plus_1 * H * N;
    int block = 256;
    int grid = (total + block - 1) / block;
    kernel_recurrence<<<grid, block>>>(states.data_ptr<float>(), cumsum_acc.data_ptr<float>(), new_states.data_ptr<float>(), B, C_plus_1, H, N);
    return new_states;
}

torch::Tensor offdiag_cuda(torch::Tensor C_t, torch::Tensor states, torch::Tensor A_cumsum, int B, int C, int L, int H, int P, int N) {
    auto Y_off = torch::zeros({B, C, L, H, P}, C_t.options());
    int total = B * C * L * H * P;
    int block = 256;
    int grid = (total + block - 1) / block;
    kernel_offdiag<<<grid, block>>>(C_t.data_ptr<float>(), states.data_ptr<float>(), A_cumsum.data_ptr<float>(), Y_off.data_ptr<float>(), B, C, L, H, P, N);
    return Y_off;
}
"""

cpp_source = """
torch::Tensor cumsum_cuda(torch::Tensor a, int B, int C, int L, int H);
torch::Tensor diag_cuda(torch::Tensor X, torch::Tensor A_cumsum, torch::Tensor B_t, torch::Tensor C_t, int B, int C, int L, int H, int P, int N);
torch::Tensor states_cuda(torch::Tensor X, torch::Tensor A_cumsum, torch::Tensor B_t, int B, int C, int L, int H, int P, int N);
torch::Tensor recurrence_cuda(torch::Tensor states, torch::Tensor cumsum_acc, int B, int C_plus_1, int H, int N);
torch::Tensor offdiag_cuda(torch::Tensor C_t, torch::Tensor states, torch::Tensor A_cumsum, int B, int C, int L, int H, int P, int N);
"""

mod = load_inline(
    name="mamba_cuda_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["cumsum_cuda", "diag_cuda", "states_cuda", "recurrence_cuda", "offdiag_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super().__init__()
        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len
        self.num_blocks = seq_length // block_len
        
        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        
    def forward(self, X, initial_states=None):
        X_blocks, A_blocks, B_blocks, C_blocks = [
            rearrange(x, "b (c l) ... -> b c l ...", l=self.block_len)
            for x in (X, self.A, self.B, self.C)
        ]
        
        A_blocks = rearrange(A_blocks, "b c l h -> b h c l")
        A_blocks = rearrange(A_blocks, "b h c l -> b c l h").contiguous()
        
        B_blocks = rearrange(B_blocks, "b c l h n -> b c l n h").contiguous()
        C_blocks = rearrange(C_blocks, "b c l h n -> b c l n h").contiguous()
        
        X_blocks = rearrange(X_blocks, "b c l h p -> b c l p h").contiguous()
        
        # 1. Cumsum A
        A_cumsum = mod.cumsum_cuda(A_blocks, self.batch_size, self.num_blocks, self.block_len, self.n_heads)
        
        # 2. Diagonal & Intra-chunk states
        Y_diag = mod.diag_cuda(X_blocks, A_cumsum, B_blocks, C_blocks, 
                               self.batch_size, self.num_blocks, self.block_len, self.n_heads, self.d_head, self.d_state)
        states = mod.states_cuda(X_blocks, A_cumsum, B_blocks, 
                                 self.batch_size, self.num_blocks, self.block_len, self.n_heads, self.d_head, self.d_state)
        
        # 3. Recurrence
        if initial_states is None:
            initial_states = torch.zeros_like(states[:, :1])
        states_cat = torch.cat([initial_states, states], dim=1)
        
        chunk_cumsum = A_cumsum[:, :, :, -1]  # B, C, H
        cumsum_acc = torch.cat([torch.zeros(self.batch_size, 1, self.n_heads, device=X.device), 
                                torch.cumsum(chunk_cumsum, dim=1)], dim=1)
        
        new_states = mod.recurrence_cuda(states_cat, cumsum_acc, 
                                         self.batch_size, self.num_blocks + 1, self.n_heads, self.d_state)
        states = new_states[:, :-1]
        
        # 4. Off-diagonal
        Y_off = mod.offdiag_cuda(C_blocks, states, A_cumsum, 
                                 self.batch_size, self.num_blocks, self.block_len, self.n_heads, self.d_head, self.d_state)
        
        # Combine and rearrange
        Y = rearrange(Y_diag + Y_off, "b c l p h -> b (c l) h p")
        return Y


def get_inputs():
    return [torch.rand(2048, 128, 8, 64).cuda()]

def get_init_inputs():
    return [2048, 128, 8, 64, 16, 64]