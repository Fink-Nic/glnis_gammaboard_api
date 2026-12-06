# GammaBoard resources

Instructions for agents installing these examples into a GammaBoard checkout.
Use its configured resource root (`resources/` by default), preserving the directory
hierarchy and any existing local edits:

| Source in this directory | Destination in GammaBoard |
| --- | --- |
| `templates/runs/` | `resources/templates/runs/` |
| `templates/tasks/`, if present | `resources/templates/tasks/` |
| `states/` | `resources/states/` |

Copy the contents into those directories; do not flatten the `gammaboard_nis/`
subfolders. Copy state resources together with their supporting files. External
symlinks outside the template root are excluded from dashboard template discovery.

- Set `sampler_command` (or a sampler's literal `command`) to the installed
  `glnis-gammaboard-sampler` executable, preferably using an absolute path.
  Existing relative paths are installation-specific.
- Match each evaluator's `state_folder` to the generated state, relative to the
  resource root. Sampler `save_path` is relative to its process `cwd` instead;
  use distinct checkpoint paths for independent training runs.
- Use literal paths for `child_run.file` and child `run.file`: GammaBoard resolves
  these before replacement expansion. Relative child paths use the submitted
  definition's base directory; loading a card directly from disk uses its parent.

Generate a state from the **GammaBoard checkout**, replacing `PATH/TO/card.toml`
with the copied card's path:

```bash
nix develop .#gammaloop --command just prepare-gammaloop-custom \
  --cwd resources \
  --card states/gammaboard_nis/PATH/TO/card.toml \
  --command "run generate"
```

This uses GammaBoard's pinned GammaLoop. The card and its relative paths resolve
from `resources/`. The output is the card's `[cli_settings.state].folder`, also
relative to `resources/`; `--output states/...` overrides it. The output directory
must not already exist. Keep the run template's `state_folder` consistent with
that output. The helper saves the final configured state on normal completion.
