#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__device__ inline float gelu_forward_val(float x) {
    const float kBeta = 0.7978845608028654f;  // sqrt(2/pi)
    const float kKappa = 0.044715f;
    float x_cube = x * x * x;
    return 0.5f * x * (1.0f + tanhf(kBeta * (x + kKappa * x_cube)));
}

__device__ inline float gelu_backward_val(float x) {
    const float kBeta = 0.7978845608028654f;
    const float kKappa = 0.044715f;
    float x_sq = x * x;
    float x_cube = x_sq * x;
    float tanh_arg = kBeta * (x + kKappa * x_cube);
    float tanh_out = tanhf(tanh_arg);
    float left = 0.5f * (1.0f + tanh_out);
    float sech_sq = 1.0f - tanh_out * tanh_out;
    float right = 0.5f * x * kBeta * (1.0f + 3.0f * kKappa * x_sq) * sech_sq;
    return left + right;
}

__global__ void bias_gelu_forward_kernel(const float* __restrict__ input,
                                         const float* __restrict__ bias,
                                         float* __restrict__ output,
                                         size_t numel,
                                         int64_t hidden) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    int64_t col = idx % hidden;
    float val = input[idx] + bias[col];
    output[idx] = gelu_forward_val(val);
}

__global__ void bias_gelu_backward_kernel(const float* __restrict__ grad_out,
                                          const float* __restrict__ input,
                                          const float* __restrict__ bias,
                                          float* __restrict__ grad_input,
                                          float* __restrict__ grad_bias,
                                          size_t numel,
                                          int64_t hidden) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    int64_t col = idx % hidden;
    float x = input[idx] + bias[col];
    float grad = grad_out[idx] * gelu_backward_val(x);
    grad_input[idx] = grad;
    atomicAdd(&grad_bias[col], grad);
}

}  // namespace

torch::Tensor fused_bias_gelu_forward_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    const auto numel = input.numel();
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    const int64_t hidden = bias.numel();

    bias_gelu_forward_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        numel,
        hidden);
    AT_CUDA_CHECK(cudaGetLastError());
    return output;
}

std::vector<torch::Tensor> fused_bias_gelu_backward_cuda(torch::Tensor grad_out,
                                                         torch::Tensor input,
                                                         torch::Tensor bias) {
    auto grad_input = torch::empty_like(input);
    auto grad_bias = torch::zeros_like(bias);

    const auto numel = input.numel();
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    const int64_t hidden = bias.numel();

    bias_gelu_backward_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        grad_out.data_ptr<float>(),
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        grad_input.data_ptr<float>(),
        grad_bias.data_ptr<float>(),
        numel,
        hidden);
    AT_CUDA_CHECK(cudaGetLastError());

    return {grad_input, grad_bias};
}
