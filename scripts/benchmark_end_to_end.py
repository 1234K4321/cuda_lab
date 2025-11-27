#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass

import tyro
from rich.console import Console

from llm_cuda_lab.experiments import benchmark_end_to_end
from llm_cuda_lab.utils import get_preferred_device


@dataclass
class Args:
    steps: int = 5
    device: str = "auto"


def main(args: Args) -> None:
    device = get_preferred_device(None if args.device == "auto" else args.device)
    console = Console()
    console.print(f"[bold]Running end-to-end benchmark on {device} for {args.steps} steps[/bold]")
    stats = benchmark_end_to_end(args.steps, device)
    console.print(
        f"Tokens/sec: {stats['tokens_per_sec']:.1f} | Elapsed: {stats['elapsed']:.2f}s for {stats['steps']} steps"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
