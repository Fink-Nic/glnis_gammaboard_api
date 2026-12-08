# GammaBoard example resources

Instructions for users and agents installing these examples. Work on copies and
preserve local edits; do not change the source cards just to accommodate a deployment.
Use the instance's configured template directory and resource roots (`resources/`
below is the standard layout). The sampler checkout name is not significant.
For a running instance, inspect `gb --instance INSTANCE --json status` and use
`configuration.paths.template_dir` and `configuration.paths.resource_roots`;
do not infer them from the checkout name or port.

## Install the resource tree

| Source here | Default destination in GammaBoard |
| --- | --- |
| `templates/runs/` | `resources/templates/runs/` |
| `templates/tasks/`, if populated | `resources/templates/tasks/` |
| `states/` and supporting inputs | `resources/states/` |

Copy directory **contents**, keeping the nested `gammaboard_nis/` hierarchy. Review
collisions before replacing existing files; do not use a destructive sync/delete.
If replacement is explicitly requested, replace the installed NIS template subtree
from the source examples, then reapply the deployment settings below. This avoids
silently retaining older task definitions alongside new ones.
Keep referenced model/graph/configuration files with the card tree. External
symlinks outside the template root are excluded from dashboard template discovery.
Copied source cards are not generated states: create native outputs in their target
runtime instead of assuming compiled libraries from another installation will load.

Before submission, adjust the deployed copies:

- `sampler_command` (or literal `command`): use an absolute executable/provider
  command visible on the sampler host. Set campaign-wide values in
  `child_replacements`. Relative sibling-checkout commands are installation-specific.
- `state_folder`: match the generated output, relative to the evaluator's resource
  root. Check the parent's `replacements.state_folder` too: a child placeholder's
  fallback is ignored when that replacement already supplies a value. Use the
  matching process/integrand/group selection and targets.
- `save_path`: a writable path seen by the sampler process, relative to its actual
  cwd if not absolute. Use distinct destinations for independent training runs.
- Device, execution mode, training/sample budgets and worker placement: choose
  these explicitly. An example may enable compilation or GPUs.

## Generate a state

**On the intended native preparation host, from the GammaBoard checkout:** replace
`PATH/TO/card.toml` with the copied card. This workflow assumes its command is
`run generate`.

```bash
nix develop .#gammaloop --command just prepare-gammaloop \
  --cwd resources \
  --card states/gammaboard_nis/PATH/TO/card.toml \
  --command "run generate"
```

The `just` recipe uses Cargo's default build profile. For a release helper, replace
`just prepare-gammaloop` with `cargo run --release --locked --example prepare_gammaloop --`
and pass the same arguments. An already-built `target/release/examples/prepare_gammaloop`
can be invoked directly inside the same Nix environment.

The card and its relative paths resolve from `resources/`. Output defaults to the
card's `[cli_settings.state].folder`, also relative to that cwd;
`--output states/...` overrides it. The output must not already exist. `--check`
checks syntax/resolved paths without generating a state or verifying imported
physics files. Normal completion saves the final configured state.
To regenerate an existing output, stop work using it and remove that generated
directory only after replacement is authorized; keep its source card and inputs.
Then generate directly at its final path. Do not generate elsewhere and move the
compiled state afterward.

For Slurm, use GammaBoard's [state preparation job](../../gammaboard/ops/slurm/README.md#prepare-native-gammaloop-states)
on a compute node. Hybrid evaluators use `GB_RESOURCE_MOUNT=/gb-resources` during
preparation. Keep that container path at evaluation time: native libraries can
embed it. Local and cluster runtimes may need separately prepared state copies.
See the [hybrid path table](../../gammaboard/ops/hybrid/README.md#hosts-versions-and-paths).

## Validate and submit

Use literal paths in `child_run.file` and `children.run.file`; these are loaded
before replacement expansion. The campaign examples refer to children as
`gammaboard_nis/...`, relative to **templates/runs**, not the campaign's own folder.
The dashboard uses that configured run-template root. When using the management
CLI, set `--base-dir` explicitly to the same absolute directory **on the service**:

```bash
# From the GammaBoard checkout, for a local service with the default layout:
export INSTANCE=/absolute/board/instance.toml
RUN_TEMPLATES=$(realpath resources/templates/runs)
CARD="$RUN_TEMPLATES/gammaboard_nis/PATH/TO/campaign.toml"
./gb --instance "$INSTANCE" run validate "$CARD" --base-dir "$RUN_TEMPLATES"
./gb --instance "$INSTANCE" run create "$CARD" --base-dir "$RUN_TEMPLATES"
```

`CARD` is read on the client; `--base-dir` and referenced child files belong to
the service filesystem. For a remote service, these may be different absolute
paths. Validation creates no run; creation above leaves it unstarted for review.
Use the dashboard or `gb run start RUN` after compatible workers are available.
Offline `gb local run validate FILE` uses the file's directory for child references;
it is not interchangeable with the root-based campaign invocation above.

See [sampler usage](../docs/usage/gammaboard.md) for process arguments, checkpoint
paths and the distinction between training, inference and fresh stages.
