# NeRF in the Wild: reproduction and mesh evaluation

EECE 7373 final project. We reproduce **NeRF in the Wild (NeRF-W)** with the unofficial
implementation [kwea123/nerf_pl](https://github.com/kwea123/nerf_pl) (branch `nerfw`; there is
no official code), then extend it:

* **Geometry:** meshes from NeRF and NeRF-W, scored against the ground-truth lego mesh.
* **In the wild:** the paper's held-out test protocol, which the repository lacks, on the
  released Brandenburg Gate model.

Upstream code runs unchanged from pinned submodules; we wrote only what it lacks. All numbers
below are in `results/`.

## Results

### Lego: images

The paper's controlled test: 99 of 100 training images get a color shift and striped occluders;
models are scored on clean test images at 200×200.

![corrupted training images](results/lego/perturbation_examples.png)

| Model | Training images | PSNR, ours | PSNR, repo README | PSNR, paper | SSIM, ours |
|---|---|---|---|---|---|
| NeRF | clean | 30.99 | 30.93 | 33.35 | 0.968 |
| NeRF | color + occluders | 18.89 | 18.83 | 15.73 | 0.846 |
| NeRF-A (appearance code only) | color + occluders | 18.90 | | | 0.863 |
| NeRF-U (transient head only) | color + occluders | 25.19 | | | 0.926 |
| NeRF-W (both) | color + occluders | 24.98 | 24.86 | 22.19 | 0.925 |

* The repository reproduces its own numbers to about 0.1 dB, not the paper's (smaller network,
  lower resolution, own settings). Its released checkpoints give 28.20, 28.50 and 24.86 dB
  (repository: 28.20, 28.60, 24.86).
* NeRF-W beats plain NeRF by 6 dB on the same corrupted images. For images, the transient head
  does the work: NeRF-U alone matches NeRF-W.
* Second runs: 31.01, 18.85 and 25.76 dB for NeRF clean, NeRF corrupted and NeRF-W.

### Lego: meshes

Chamfer distance to the ground-truth mesh, ×10⁻³, lower is better (density threshold 20).

| Model | Training images | Run 1 | Run 2 |
|---|---|---|---|
| NeRF | clean | 9.92 | 9.94 |
| NeRF | color + occluders | 14.66 | 25.10 |
| NeRF-A | color + occluders | 15.59 | |
| NeRF-U | color + occluders | 116.92 (14.69 unfiltered) | |
| NeRF-W | color + occluders | 11.31 | 11.58 |

* **NeRF-W protects the geometry.** It recovers 71% (run 1) and 89% (run 2) of the accuracy
  corruption costs plain NeRF. Plain NeRF's second run grew false geometry out to the edge of
  the extraction box.
* **Only both additions together do it.** NeRF-A's mesh keeps the occluders. NeRF-U puts too
  little density on the true surface (median 24, against 107 for NeRF-W), so its mesh falls
  apart at threshold 20.
* **The threshold changes the size, not the direction.** NeRF-W stays ahead of plain NeRF at
  every threshold from 5 to 40, recovering 47 to 95%. Above 40 our largest-component filter
  cuts NeRF-W's mesh in half; unfiltered, it stays ahead
  (`results/lego/lego_threshold_raw_check.txt`).

![meshes colored by their own model](results/animations/lego_meshes_colored.gif)

*Columns: test image, NeRF clean, NeRF corrupted, NeRF-W corrupted. Plain NeRF bakes the
occluders into its surface. With NeRF-A and NeRF-U added: `results/lego/lego_meshes_colored_ablation.png`.*

![Chamfer distance against density threshold](results/lego/chamfer_vs_threshold.png)

### Brandenburg Gate

The released NeRF-W checkpoint, scored on 10 held-out tourist photos with the paper's protocol:
fit the appearance code on the left half of each photo, measure PSNR on the right half.

| Model | PSNR, right half (dB) |
|---|---|
| Released checkpoint, no fitting | 11.27 |
| Released checkpoint, appearance fitted | **21.69** |
| NeRF-W paper, its own model | 29.08 |
| NeRF-W paper, plain NeRF baseline | 21.05 |

The released model falls 7.4 dB short of the paper. A five times longer fit adds only 0.08 dB,
so the gap is the model, not the fitting. (The lower-resolution checkpoint reaches 26.38 dB,
but on 1/8-size images, which is not comparable.)

![one geometry, many appearances](results/animations/brandenburg_appearance.gif)

![held-out photos and meshes from the same cameras](results/brandenburg/brandenburg_comparison.png)

*Columns: held-out photo, NeRF-W mesh, nerf2mesh on the photos, nerf2mesh on NeRF-W renders.
nerf2mesh has no appearance or transient model and fills the sky with surfaces. More
animations are in `results/animations/`.*

### nerf2mesh (validation and comparison)

| Lego mesh | Chamfer ×10⁻³ |
|---|---|
| nerf2mesh, 800 px, ours (paper: 5.85) | 5.42 |
| nerf2mesh, published mesh | 5.80 |
| nerf2mesh, 200 px, ours | 12.27 |
| NeRF + marching cubes, 200 px | 9.92 |

Our Chamfer evaluation reproduces nerf2mesh's published number to 1%, which validates the
metric. At 200 px nerf2mesh is no better than marching cubes on NeRF, so its lead at 800 px
comes from resolution.

## How to run it

Needs a SLURM cluster with NVIDIA GPUs (V100, A100 or T4 for torch 1.7.1), internet on compute
nodes, and [`uv`](https://docs.astral.sh/uv/). Scripts are written for Northeastern's Explorer
cluster: change the partition names in `#SBATCH` lines for another cluster.

```bash
# on your machine
git clone --recurse-submodules https://github.com/oliverkristianfritsche/eece7373-nerf-in-the-wild.git
cd eece7373-nerf-in-the-wild
bash deploy.sh <ssh-host> '/scratch/$USER/eece7373_nerfw'   # copies the repo to <root>/code
# on the cluster, from the project root; start each job after the one before has finished
cd /scratch/$USER/eece7373_nerfw
```

**No training (about 1 hour, mostly CPU).**

```bash
sbatch code/envs/setup_nerfw.sbatch                # environment, lego data, released checkpoints
sbatch code/envs/setup_mesh_eval.sbatch            # mesh-evaluation environment
sbatch code/nerfw/eval_released.sbatch             # -> 28.20, 28.50, 24.86 dB
sbatch code/gt/fetch_and_export.sbatch             # ground-truth lego mesh
sbatch code/nerfw/extract_meshes.sbatch            # marching cubes on every checkpoint
sbatch code/nerf2mesh/fetch_published_lego.sbatch  # nerf2mesh's published lego mesh
sbatch code/mesh_eval/eval_cd.sbatch               # Chamfer -> 5.80 for the published mesh
sbatch code/mesh_eval/render_lego.sbatch           # renders for the figures
sbatch code/mesh_eval/make_figures.sbatch
```

**Training (6 to 12 GPU hours per run).**

```bash
bash code/nerfw/submit_lego_runs.sh                # NeRF clean; NeRF, NeRF-A, NeRF-U, NeRF-W corrupted
SEEDS="2" bash code/nerfw/submit_lego_runs.sh      # optional second runs
# then rerun extract_meshes and eval_cd, and:
sbatch code/mesh_eval/threshold_sweep.sbatch
sbatch code/mesh_eval/threshold_raw_check.sbatch
sbatch code/mesh_eval/extra_analyses.sbatch        # SSIM, density at the true surface
sbatch code/nerfw/color_meshes.sbatch              # colored meshes
sbatch code/mesh_eval/make_animations.sbatch
```

**Brandenburg Gate.**

```bash
sbatch code/brandenburg/fetch_data.sbatch          # 4.3 GB
sbatch code/brandenburg/nerfw_mesh.sbatch
sbatch code/brandenburg/nerfw_eval_test.sbatch     # -> "no fit 11.27, fitted 21.69"
sbatch code/brandenburg/make_gifs.sbatch
sbatch code/brandenburg/appearance_sweep.sbatch    # needs n2m_prepare_data below first
```

**nerf2mesh (optional).**

```bash
sbatch code/nerf2mesh/setup_nerf2mesh.sbatch
sbatch --export=ALL,EXP=lego_800,DOWNSCALE=1 code/nerf2mesh/train_eval.sbatch
sbatch --export=ALL,EXP=lego_200,DOWNSCALE=4 code/nerf2mesh/train_eval.sbatch
sbatch code/brandenburg/n2m_prepare_data.sbatch
sbatch code/brandenburg/n2m_train.sbatch
sbatch code/brandenburg/n2m_export_render.sbatch
# on NeRF-W renders: nerfw_render_clean.sbatch with SHARD=0 and SHARD=1 (N_SHARDS=2),
# then n2m_train and n2m_export_render with --export=ALL,RUN=nerfw
```

Logs are in `logs/`, each starting with the deployed commits. The no-training steps were
rerun from an empty folder and gave identical numbers.

## Methods in brief

* **Meshes:** static density of the fine network on a 512³ grid, marching cubes at density 20,
  largest connected component (the recipe of nerf_pl's `extract_color_mesh.py`).
* **Chamfer:** the nerf2mesh author's script
  ([issue #46](https://github.com/ashawkey/nerf2mesh/issues/46)). It casts rays from the 200 test
  cameras, keeps first hits, samples 250,000 points, and averages the two directions.
* **Ground truth:** exported from the original Blender lego scene
  ([re-upload](https://github.com/bmild/nerf/issues/198), pinned by SHA-256 in `config.sh`).
* **Brandenburg test:** a 48-d appearance vector fitted on the left half (300 Adam steps, lr
  0.05), PSNR on the right half, static scene only.

**Code we wrote** (everything else is upstream): `nerfw/extract_mesh.py`,
`nerfw/color_mesh.py`, `gt/export_gt_mesh.py`, `mesh_eval/eval_cd.py` and the threshold and
SSIM analyses, and `brandenburg/nerfw_eval_test.py`. nerf2mesh needs one documented one-line
patch (`nerf2mesh/nerf2mesh_blender_mask.patch`).

**Limitations:**
* One or two runs per model, at 200×200.
* Mesh scores depend on the density threshold.
* PSNR and single-scale SSIM only; the paper reports MS-SSIM and LPIPS.
* We did not train a Phototourism model ourselves.

## Layout

```
config.sh, deploy.sh   pinned versions and paths; copy the repo to the cluster
external/              nerf_pl @ 2dd2759 (branch nerfw), nerf2mesh @ ec7f930 (submodules)
envs/                  environment setup jobs
nerfw/                 training, evaluation, mesh extraction and coloring
gt/                    ground-truth lego mesh
mesh_eval/             Chamfer, threshold sweep, SSIM, renders, figures, animations
brandenburg/           Brandenburg Gate: mesh, held-out PSNR, animations, nerf2mesh runs
nerf2mesh/             nerf2mesh setup and lego jobs
results/               every number, figure and animation above
```

## Credits

NeRF-W: Martin-Brualla et al., CVPR 2021; implementation [kwea123/nerf_pl](https://github.com/kwea123/nerf_pl).
nerf2mesh: Tang et al., ICCV 2023, [ashawkey/nerf2mesh](https://github.com/ashawkey/nerf2mesh).
Lego: NeRF synthetic dataset (Mildenhall et al.), model by Blend Swap user Heinzelnisse, CC BY.
Brandenburg Gate: Image Matching Challenge 2020 Phototourism release; split from the NeRF-W project page.
