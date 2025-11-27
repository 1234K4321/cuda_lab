#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass

import tyro
from rich.console import Console
from rich.table import Table

from llm_cuda_lab.experiments import benchmark_bias_gelu, benchmark_rmsnorm
from llm_cuda_lab.utils import get_preferred_device


@dataclass
class Args:
    device: str = "auto"


def main(args: Args) -> None:
    device = get_preferred_device(None if args.device == "auto" else args.device)
    console = Console()
    console.print(f"[bold]Running single-op benchmarks on {device}[/bold]")

    bias_stats = benchmark_bias_gelu(device)
    rms_stats = benchmark_rmsnorm(device)

    table = Table(show_lines=True)
    table.add_column("Benchmark")
    table.add_column("Baseline ms")
    table.add_column("Fused ms")
    table.add_column("Speedup")

    table.add_row(
        "Bias+GELU",
        f"{bias_stats['baseline_ms']:.3f}",
        f"{bias_stats['fused_ms']:.3f}",
        f"{bias_stats['speedup']:.2f}x",
    )
    table.add_row(
        "RMSNorm+Residual",
        f"{rms_stats['baseline_ms']:.3f}",
        f"{rms_stats['fused_ms']:.3f}",
        f"{rms_stats['speedup']:.2f}x",
    )
    console.print(table)


if __name__ == "__main__":
    main(tyro.cli(Args))
