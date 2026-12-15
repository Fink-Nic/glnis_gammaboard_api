# type: ignore
"""GammaBoard worker entry point; its feedback includes each draw's outer weight."""
from __future__ import annotations

from gammaboard_process import run_sampler
from gammaboard_sampler import GammaBoardProcessSampler


def main() -> None:
    run_sampler(GammaBoardProcessSampler)


if __name__ == "__main__":
    main()
