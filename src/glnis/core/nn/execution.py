"""Runtime callables owned by an orchestrator, outside proposal checkpoints."""
from copy import deepcopy
from dataclasses import dataclass, field
import os

import torch

from glnis.utils.types import BuildFromKind, Config


class SamplerExecution(BuildFromKind):
    KIND = "eager"
    DEFAULT_KIND = "eager"

    def __init__(self, module):
        self.sample = module.sample
        self.prob = module.prob
        self.cuda_graphs = False


@dataclass
class TorchCompileConfig(Config):
    backend: str = "inductor"
    sample: dict | bool = False
    prob: dict | bool = False

    def __post_init__(self):
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("execution.backend must be a nonempty string")
        for name, dynamic in (("sample", True), ("prob", False)):
            options = getattr(self, name)
            if not isinstance(options, (dict, bool)):
                raise ValueError(f"execution.{name} must be a table or boolean")
            if options is not False:
                options = {} if options is True else deepcopy(options)
                options["options"] = {"fallback_random": True, **options.get("options", {})}
                # torch.compile rejects mode together with options. Resolve the mode
                # to its Inductor preset, as torch.compile does; explicit options,
                # including fallback_random, take precedence over the preset.
                mode = options.pop("mode", None)
                if mode and mode != "default":
                    if options.get("backend", self.backend) != "inductor":
                        raise ValueError(f"execution.{name}.mode is only supported by the inductor backend")
                    from torch._inductor import list_mode_options

                    modes = list_mode_options()
                    if mode not in modes:
                        raise ValueError(f"execution.{name}.mode must be one of: {', '.join(modes)}")
                    preset = list_mode_options(mode, options.get("dynamic", dynamic))
                    options["options"] = {**preset, **options["options"]}
                setattr(self, name, {"fullgraph": True, "dynamic": dynamic, **options})


class TorchCompileExecution(SamplerExecution):
    KIND = "torch_compile"
    DEFAULT_KIND = "torch_compile"

    def __init__(self, module, **kwargs):
        super().__init__(module)
        self.cfg = TorchCompileConfig.from_kwargs(**kwargs)
        for name in ("sample", "prob"):
            options = getattr(self.cfg, name)
            if options is False:
                continue
            options = {"backend": self.cfg.backend, **options}
            if options["backend"] == "inductor":
                # Preserve the arithmetic used by our compilation benchmarks
                # across Triton's default change, while honoring user overrides.
                os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
                self.cuda_graphs |= bool(options["options"].get("triton.cudagraphs", False))
            setattr(self, name, torch.compile(getattr(module, name), **options))
