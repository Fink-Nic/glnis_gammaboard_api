# Build and run the sampler on UBELIX

The image installs the Python sampler and prebuilt CUDA-enabled PyTorch wheels
on a standard Python 3.13 / Debian Bookworm base. There is no Nix installation,
CUDA toolkit build, driver installation, or custom library-discovery code in the
container. The default image is core-only. GammaBoard runs its evaluator in its
own environment; that does not require a GammaLoop backend in this sampler image.
GammaBoard's process SDK is compiled from its `main` branch during the build with
a temporary Rust toolchain, which the build removes afterwards.

Use the optional native backend only when the sampler itself reads GammaLoop
states for coordinate mappings. `--with-gammaloop` adds the Rust companion,
Symbolica and Pydot. It can take substantially longer to build.

## Submit from the login node

Clone the sampler next to GammaBoard on shared storage. Replace `PROJECT` with
your shared project directory:

```bash
cd /storage/research/itp_localunitaritydata/PROJECT
git clone https://github.com/Fink-Nic/glnis_gammaboard_api.git
cd glnis_gammaboard_api
module load Python
python3 --version  # Python 3.11.8 or newer for the submission helper
python3 ubelix.py --dry-run
python3 ubelix.py
```

The login node only freezes source files and calls `sbatch`. Image creation is
performed by the batch job on a CPU compute node. As in GammaBoard's
`ops/slurm/gbops/builds.py`, the queued build uses an immutable source archive
and a frozen copy of the build helper; edits and branch changes after submission
do not affect it. Unpacking and container assembly use the job's `TMPDIR`, or
local `/tmp` when unset. Only source archives, records, downloads and finished
images are stored alongside the shared checkout.

The helper needs only the Python standard library and `sbatch`. Apptainer must
be available on the compute node; UBELIX normally provides it without loading a
module. No GPU allocation is needed to build or perform the CPU smoke test.
Compute nodes need access to Docker Hub, PyPI, the PyTorch wheel index, GitHub,
the Rust installer (`sh.rustup.rs`, `static.rust-lang.org`) and crates.io.
See the official [container guide](https://hpc-unibe-ch.github.io/runjobs/scheduled-jobs/container-jobs/).

Defaults are account `gratis`, partition `epyc2`, four CPUs, 32 GB RAM and two
hours. Override the allocation or output as needed:

```bash
python3 ubelix.py --cpus 8 --mem 64G --time 04:00:00
python3 ubelix.py --account ACCOUNT --partition PARTITION --qos QOS
python3 ubelix.py --with-gammaloop --time 06:00:00 --output glnis-gammaloop.sif
```

Relative output/cache paths resolve against the checkout. `--cache` changes the
Apptainer download cache; it caches base-image downloads, not pip or Rust build
artifacts. `python3 ubelix.py --help` lists the options. Source snapshots include
local edits but exclude compiled Python/native artifacts. They do not include
Nix files, a virtual environment, generated physics states, or credentials.

## Monitor and publish

Submission prints the job ID and exact build-record path. Replace `JOB_ID` and
`BUILD_IDENTIFIER` below with those values:

```bash
BUILD_JOB_ID=JOB_ID
squeue -j "$BUILD_JOB_ID"
tail -f "logs/slurm/build/glnis-build-$BUILD_JOB_ID.out"
tail -f "logs/slurm/build/glnis-build-$BUILD_JOB_ID.err"
sacct -j "$BUILD_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
cat artifacts/ubelix/build-BUILD_IDENTIFIER/build.json
```

The record moves from `submitted` to `running`, then `completed` or `failed`.
Slurm remains authoritative for jobs killed before Python can update the record.
The build log prints its scratch directory and normal apt/pip/compiler output.

The job runs `apptainer test --cleanenv` with a temporary writable home and `/tmp`.
Its smoke test trains a small six-dimensional mixed proposal, checks densities,
and restores a checkpoint. Native builds also check the companion import.
An image is published only after these checks succeed: a temporary copy on the
output filesystem is atomically renamed to `glnis.sif`. Failed builds/tests leave
an existing image untouched. An output lock rejects concurrent builds of the
same image. The record retains the source SHA-256, selected PyTorch profile and
final image SHA-256. Installed package versions are recorded inside the image at
`/usr/local/share/glnis/packages.txt`.

Files created by this workflow:

```text
glnis.sif                         # image after a successful build
glnis.sif.lock                    # persistent output lock; leave it in place
artifacts/ubelix/build-*/build.py # frozen job helper
artifacts/ubelix/build-*/source.tar
artifacts/ubelix/build-*/build.json
artifacts/ubelix/downloads/        # Apptainer base-image download cache
logs/slurm/build/glnis-build-<job-id>.{out,err}
```

Remove old build directories only after their jobs finish. The archive and
helper remain available to diagnose or reproduce the source used by a job.
The Python base tag and unpinned Python/Git dependencies can change between
builds; the record and installed-package manifest describe what was actually
built. This is not a fully locked package environment. The manifest records the
GammaBoard commit of the installed process SDK; run the image with a GammaBoard
service of that revision.

For a local build on a machine with working Apptainer, run from the checkout:

```bash
apptainer build glnis.sif apptainer.def
# Optional backend:
apptainer build --build-arg WITH_GAMMALOOP=1 glnis-gammaloop.sif apptainer.def
```

Do not run those build commands on a cluster login node. Use `ubelix.py` there.
The definition uses Apptainer's normal fakeroot handling; it does not remap UIDs
itself or override the cluster's fakeroot setup.

## GPU runtime: what is needed

A working host driver is necessary, but the Python application also needs a
CUDA-enabled PyTorch build. The image supplies the latter from PyTorch's official
wheel index. The current default is PyTorch 2.14.1 with CUDA 12.6. No CUDA/cuDNN
module needs to be loaded for this image. The host driver and GPU architecture
must support the selected wheel; confirm this during the first GPU allocation.
Use `--torch-version` and `--torch-index` to select another supported combination
when building. Local builds use the corresponding `TORCH_VERSION` and
`TORCH_INDEX` build arguments. See [PyTorch's wheel combinations](https://pytorch.org/get-started/previous-versions/).

At execution, `apptainer exec --nv` provides the host's driver libraries and GPU
devices. Let Apptainer manage these bindings and its library path. Do not bind
an entire host CUDA installation, add host system library directories, or set
`TRITON_LIBCUDA_PATH` for the image. Its standard library loader and installed
C++ compiler are sufficient. This follows [Apptainer's GPU setup](https://apptainer.org/docs/user/latest/gpu.html).

With `--cleanenv`, explicitly forward Slurm's assigned device mask in the worker
job, after the allocation starts:

```bash
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?request a Slurm GPU first}"
if [ -n "${CUDA_DEVICE_ORDER:-}" ]; then
    export APPTAINERENV_CUDA_DEVICE_ORDER="$CUDA_DEVICE_ORDER"
fi
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export APPTAINERENV_TORCHINDUCTOR_COMPILE_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# Only when the sampler needs the optional native backend:
# export APPTAINERENV_SYMBOLICA_LICENSE="$SYMBOLICA_LICENSE"
```

This preserves the allocated devices and their ordering. Sampler `gpu_id="auto"`
chooses within that set; it does not allocate GPUs or bypass Slurm.
The thread settings keep numerical work and compiler workers within the CPU
allocation.
The application does not force 64 CPU threads at startup. The Inductor policy
sets `TRITON_DEFAULT_FP_FUSION=1` only when unset, avoiding Triton's warning about
its changing default while preserving the measured arithmetic. An explicit
`APPTAINERENV_TRITON_DEFAULT_FP_FUSION=0` is honored.

## Data and compiler-cache bindings

UBELIX network-storage paths must be bound explicitly. Resolve symlinks and bind
the actual project directory, rather than just `/scratch` or `/storage`. See
[UBELIX's filesystem-binding instructions](https://hpc-unibe-ch.github.io/runjobs/scheduled-jobs/container-jobs/#binding-network-file-systems-in-the-container).

For a process sampler launched directly in its allocation, use explicit paths
visible to the GammaBoard sampler node, for example:

```toml
command = ["apptainer", "exec", "--cleanenv", "--nv", "--bind", "/shared/project/checkpoints:/checkpoints", "--pwd", "/checkpoints", "/shared/project/images/glnis.sif", "glnis-gammaboard-sampler"]
cwd = "$resources/.."
```

Create the host checkpoint directory and set sampler `save_path` to a distinct
path under `/checkpoints`. The provider's `--pwd` overrides the outer process cwd.
Bind other required inputs separately. In the
[baseline card](../../examples/templates/runs/gammaboard_nis/gammaloop_train_sample.toml),
replace `sampler_command` and adjust checkpoint paths in the deployed copy; for a
campaign, place the shared command in `child_replacements`.

For a local GammaBoard controller with Slurm sampler/evaluator nodes, follow
[GammaBoard's hybrid workflow](../../../gammaboard/ops/hybrid/README.md#optional-move-the-sampler-into-slurm).
Its `/gb-process-sampler` wrapper supplies the nested container invocation and
`/checkpoints` bind. Do not assume outer-container resource or cache mounts carry
into the provider. Keep this guide as the image/GPU/cache reference, and that guide
as the node submission/connection reference.

Compilation also needs a writable cache. Reuse it across workers of the same
software/device setup, for example:

```bash
mkdir -p /scratch/network/users/$USER/glnis-compile
CACHE=$(realpath /scratch/network/users/$USER/glnis-compile)
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/cache/inductor
export APPTAINERENV_TRITON_CACHE_DIR=/cache/triton
apptainer exec --cleanenv --nv --bind "$CACHE:/cache" glnis.sif glnis-check --device cuda:0 --compile
```

Add that same explicit cache bind to a GammaBoard process command if it uses
these environment variables. The image itself is read-only. Compiler caches are
runtime data and are not stored in sampler checkpoints. GammaBoard's current
300-second process request deadline still applies to first compilation; see
[the process guide](../../docs/usage/gammaboard.md#compilation-and-the-process-deadline).

## UBELIX validation status

The corrected core CPU smoke checks passed on UBELIX on 2026-12-01 with
Apptainer 1.5.5, Python 3.13 and PyTorch 2.14.1 / CUDA 12.6 wheels. Job `24229106`
ran on `bnode014`: training, density checks and recovery after checkpoint
acknowledgement passed inside the image. Injecting a failed sampler check made
`apptainer test` return exit code 17, confirming that a successful native-import
check cannot mask an earlier failure.

The rootless core build and its bundled `apptainer test --cleanenv` also passed
as job `24229102` on `bnode052`, publishing the updated `glnis.sif`. Its record is
`artifacts/ubelix/build-45qv5tb6/build.json`; the injected-failure check logs are
under `artifacts/ubelix/smoke-validation-_rnj9ozf/`.

GPU validation also passed on 2026-12-01: job `24229522` ran on `gnode30` with
one NVIDIA GeForce RTX 4090 (compute capability 8.9), driver `590.48.01`, and
the same PyTorch/CUDA versions. The allocation used account `gratis`, partition
`gpu-invest`, QoS `job_gpu_preemptable`, four CPUs, 24 GB RAM and a 20-minute
limit with `--no-requeue`. The regular `gpu` partition's gratis GPU quota was
full. Check the current limits with `sqos`; the tested preemptable allocation
can be interrupted by higher-priority jobs.

The installed `glnis-check --device cuda:0` passed in eager mode and with
`--compile`, then passed again in a fresh compiled process using the same
compiler cache. Each run trained the small six-dimensional, three-category
mixed proposal for two updates in float64, checked densities, published its
checkpoint and recovered the same samples and weights. Slurm's device mask
was forwarded into the container, which saw exactly one GPU. Only `--nv` and
the writable home, temporary directory and cache binds were needed; no host
CUDA module or additional driver-library bindings were used.

| RTX 4090 check | Whole-process wall time |
| --- | ---: |
| Eager | 9.34 s |
| Compiled, empty compiler cache | 87.33 s |
| Compiled, fresh process using the populated cache | 29.09 s |

These times include process startup, training and checkpoint recovery for the
small smoke model. Measure campaign request latency with the actual network
and batch sizes. Eager and compiled cache directories were isolated, since
eager GPU operations can also populate Triton's cache.

The tested image SHA-256 was
`89ab9c2998704af040a696f63650a3635d2fff3dc557c6bbb05306f1807c46a4`.
The temporary Slurm script, logs and caches are outside the repository under
`/storage/homefs/nf15w069/glnis-validation/gpu-zq5_8937/`; the script is
`gpu-check.sbatch` and the successful logs are `slurm-24229522.{out,err}`.
Eager checks also passed on an H100 NVL in job `24229494` on `gnode27`; that job
ended in `PREEMPTED` before compiled validation completed. H100 compilation
and the optional native image remain unverified.

Remaining cluster checks:

1. Build the optional native profile, check its companion import, and exercise
   a state-backed mapping with the actual GammaLoop state and license.
2. Complete compiled validation on the H100 and check any other GPU types used
   for campaigns. Confirm current allocations and limits with the
   [gratis account guide](https://hpc-unibe-ch.github.io/runjobs/partitions/#gratis)
   and [GPU job guide](https://hpc-unibe-ch.github.io/runjobs/scheduled-jobs/gpus/).
3. Measure compilation and recovery for the campaign's actual network and batch
   sizes, including GammaBoard's process deadline.
4. Confirm data/checkpoint binds are writable where intended, and send a small
   GammaBoard training/inference task through the process protocol. Test a
   deliberately failed build and verify it leaves the previous SIF usable.
5. Rebuild the core image with the compiled GammaBoard process SDK and repeat the
   CPU and GPU smoke checks; the results above predate it.

Keep the job logs and record the tested GPU, driver, image hash and package
manifest before treating an image as validated for cluster production.
