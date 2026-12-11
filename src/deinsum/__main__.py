"""Run the worked examples via python -m deinsum."""

import argparse

from .kernels import fusion, gemm, mttkrp


def main() -> None:
    """Run the selected note's numerical and I/O comparison."""
    examples = {"gemm": gemm.demonstrate, "fusion": fusion.demonstrate, "mttkrp": mttkrp.demonstrate}
    parser = argparse.ArgumentParser(prog="python -m deinsum", description="Replay a sequential I/O research note.")
    parser.add_argument("example", choices=examples)
    args = parser.parse_args()
    examples[args.example]()


if __name__ == "__main__":
    main()
