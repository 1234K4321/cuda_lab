# CUDA LLM Kernel Lab

This repo is a playground for experimenting with bespoke CUDA kernels across PyTorch C++ extensions and Triton, then wiring them into an end-to-end tiny LLM training loop. It demonstrates:

- A fused Bias+GELU kernel implemented in CUDA/C++ and exposed through `torch.utils.cpp_extension`.
- A Triton RMSNorm + residual-add kernel that serves as a multi-op fusion example.
- A miniature decoder-only Transformer that mixes the custom kernels with standard PyTorch ops.
- Benchmark and profiling scripts that compare fused vs. baseline implementations and capture end-to-end throughput.

The code is structured so it still runs on CPU-only systems (falling back to PyTorch ops) while keeping the CUDA/Triton sources ready for GPU builds.

## Repository layout

```
├── requirements.txt                # Python deps (torch, triton, tyro, rich)
├── src/llm_cuda_lab
│   ├── kernels
│   │   ├── cpp_extension           # CUDA/C++ extension sources
│   │   │   ├── fused_bias_gelu.cpp
│   │   │   ├── fused_bias_gelu_kernel.cu
│   │   │   └── bias_gelu.py        # Python autograd bridge + fallback path
│   │   └── triton
│   │       └── rmsnorm.py          # Triton RMSNorm + residual kernel
│   ├── models
│   │   ├── transformer_block.py    # Uses fused ops inside attention/MLP
│   │   └── toy_llm.py              # Tiny decoder-only Transformer
│   └── experiments
│       └── benchmarks.py           # Helpers for benchmarking/profiling
├── scripts
│   ├── benchmark_single_ops.py     # Bias+GELU + RMSNorm comparisons
│   ├── benchmark_end_to_end.py     # Tiny LLM training throughput
│   └── profile_kernels.py          # Torch profiler driver
└── results
    └── benchmarks_cpu.txt          # Latest measurements gathered on this machine
```

## Setup

1. Install dependencies (PyTorch + tooling). On macOS/CPU this looks like:
   ```bash
   python3 -m pip install torch>=2.2.0 tyro>=0.6.0 rich>=13.7.0 numpy
   ```
   Triton wheels are only published for Linux + CUDA; if you do have a GPU Linux box, install `triton>=2.1.0` as well to enable the fused kernel.
2. Point `PYTHONPATH` to `src` (or `pip install -e .` if you wrap this repo as a package):
   ```bash
   export PYTHONPATH=$(pwd)/src:$PYTHONPATH
   ```

## Custom kernels

### PyTorch C++/CUDA extension (`kernels/cpp_extension`)
- `fused_bias_gelu_kernel.cu` implements forward/backward CUDA kernels that add a learned bias, apply GELU, and accumulate gradients for both input and bias in one pass.
- `fused_bias_gelu.cpp` registers the kernels with PyTorch.
- `bias_gelu.py` lazily builds/loads the extension when CUDA is available, and falls back to a pure PyTorch autograd implementation otherwise.

### Triton kernel (`kernels/triton/rmsnorm.py`)
Implements RMSNorm followed by scaling and residual-add as a single Triton kernel. When Triton or CUDA is missing the code automatically reverts to the PyTorch formulation so scripts can still run.

### End-to-end model (`models/`)
- `transformer_block.py` defines `CustomTransformerBlock`, blending the fused MLP and Triton RMSNorm block inside attention and feed-forward sublayers.
- `toy_llm.py` stacks those blocks into a compact GPT-style model for benchmarking/training.

## Running benchmarks

All scripts accept `--device cpu|cuda|auto`.

```bash
PYTHONPATH=src python3 scripts/benchmark_single_ops.py --device auto
PYTHONPATH=src python3 scripts/benchmark_end_to_end.py --steps 5 --device auto
```

The single-op benchmark compares the fused kernels against unfused PyTorch baselines, while the end-to-end benchmark reports tokens/sec for a short training run of the toy LLM.

## Profiling

Use the profiler driver to capture CPU and (if available) CUDA timelines via `torch.profiler`:

```bash
PYTHONPATH=src python3 scripts/profile_kernels.py --steps 5 --device auto
```

On GPU hosts you can additionally attach Nsight Systems/Compute to the same scripts because kernels are launched through the usual PyTorch streams.

## Current results (CPU-only host)

| Benchmark                | Baseline ms | Fused ms | Speedup |
|--------------------------|-------------|----------|---------|
| Bias+GELU (backward)     | 4.01        | 6.71     | 0.60x   |
| RMSNorm + residual (fwd) | 0.84        | 0.84     | 1.00x   |

End-to-end tiny LLM (3 steps, seq_len=64, batch=8) achieved **32.6k tokens/sec** on CPU. Results come from `results/benchmarks_cpu.txt` and mainly serve as a sanity check—the fused CUDA/Triton paths require an NVIDIA GPU to exhibit their actual speedups.

## Next steps

1. Run the same scripts on a CUDA-enabled workstation to trigger the custom kernels and collect GPU profiler traces.
2. Extend the project with more kernels (FlashAttention-style softmax, fused rotary embeddings, etc.).
3. Swap the synthetic data loader with a tiny language dataset (e.g., WikiText-2) to validate convergence behavior.
