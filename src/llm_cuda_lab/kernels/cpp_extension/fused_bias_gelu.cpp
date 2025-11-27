#include <torch/extension.h>

// Forward declarations from the CUDA translation unit.
torch::Tensor fused_bias_gelu_forward_cuda(torch::Tensor input, torch::Tensor bias);
std::vector<torch::Tensor> fused_bias_gelu_backward_cuda(torch::Tensor grad_out,
                                                         torch::Tensor input,
                                                         torch::Tensor bias);

torch::Tensor fused_bias_gelu_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Only float32 tensors are supported");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Only float32 bias tensors are supported");
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(input.size(-1) == bias.numel(), "Last dim must match bias size");

    return fused_bias_gelu_forward_cuda(input.contiguous(), bias.contiguous());
}

std::vector<torch::Tensor> fused_bias_gelu_backward(torch::Tensor grad_out,
                                                    torch::Tensor input,
                                                    torch::Tensor bias) {
    TORCH_CHECK(grad_out.dtype() == torch::kFloat32, "Only float32 tensors are supported");
    TORCH_CHECK(grad_out.is_cuda() && input.is_cuda() && bias.is_cuda(),
                "All tensors must be CUDA tensors");

    return fused_bias_gelu_backward_cuda(grad_out.contiguous(), input.contiguous(), bias.contiguous());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_bias_gelu_forward", &fused_bias_gelu_forward, "Fused Bias+GELU forward");
    m.def("fused_bias_gelu_backward", &fused_bias_gelu_backward, "Fused Bias+GELU backward");
}
