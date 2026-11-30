# NeRF in the Wild: reproduction and mesh comparison

EECE 7373 final project. We reproduce results of **NeRF in the Wild (NeRF-W)** with the
unofficial implementation [kwea123/nerf_pl](https://github.com/kwea123/nerf_pl) (branch `nerfw`;
there is no official code), then extend it:

* **Geometry.** The paper evaluates images only. We extract meshes from NeRF and NeRF-W models
  and measure them against the ground-truth lego mesh with a validated Chamfer protocol
  (sections 3 and 4), and against [nerf2mesh](https://github.com/ashawkey/nerf2mesh).
* **In the wild, with a number.** We implement the paper's test protocol for tourist photographs,
  which the repository leaves out, and measure the released Brandenburg Gate model (section 7).
* **Colored meshes and animations** that show what each model learned (sections 5 and 6).

Everything runs on a SLURM cluster from the scripts in this repository. The two upstream
repositories are git submodules pinned to exact commits. nerf_pl is run unmodified; nerf2mesh
needs one documented one-line patch to load the lego dataset.

## Results

### 1. The repository reproduces its own published numbers

Test PSNR on the 200 lego test images at 200x200 (the resolution the repository author used).

| Model (training data) | Ours | nerf_pl README | NeRF-W paper, Table 3 |
|---|---|---|---|
| NeRF (clean lego), trained by us | 30.99 | 30.93 | 33.35 |
| NeRF (color + occluders), trained by us | 18.89 | 18.83 | 15.73 |
| NeRF-W (color + occluders), trained by us | 24.98 | 24.86 | 22.19 |
| NeRF-A (color), released checkpoint | 28.20 | 28.20 | 30.66 |
| NeRF-U (occluders), released checkpoint | 28.50 | 28.60 | 23.47 |
| NeRF-W (color + occluders), released checkpoint | 24.86 | 24.86 | 22.19 |

The repository matches itself to about 0.1 dB, and it shows the paper's central effect: on
the same corrupted training images NeRF-W is 6.1 dB better than plain NeRF (24.98 against
18.89). It does not match the paper's numbers, and says so: it
uses a smaller network (256 units instead of 512), 200x200 images and its own
hyperparameters, and the paper reports the mean of five runs where ours are single runs.
Files: `results/lego/eval_*.txt`.

The repository prints PSNR only. We add SSIM, computed from the test renders it saves
(`mesh_eval/image_metrics.py`; single-scale SSIM, where the paper reports MS-SSIM, so these are
not comparable with the paper's values). It tells the same story:

| Model (training data), trained by us | PSNR | SSIM |
|---|---|---|
| NeRF (clean lego) | 30.99 | 0.968 |
| NeRF (color + occluders) | 18.89 | 0.846 |
| NeRF-A, appearance embedding only (color + occluders) | 18.90 | 0.863 |
| NeRF-U, transient head only (color + occluders) | 25.19 | 0.926 |
| NeRF-W, both (color + occluders) | 24.98 | 0.925 |

File: `results/lego/lego_image_metrics.txt` (its PSNR column is computed from the saved 8-bit
renders and can differ from `eval.py`'s in the second decimal).

**Ablation.** On lego the transient head does the work: NeRF-U alone matches NeRF-W
(0.2 dB apart, single runs), while the appearance embedding alone gives nothing over plain NeRF.
Our reading: the occluders cause most of the error, and the per-image transient head can also
absorb the color shifts.

**Second seeds.** The repository sets no seed, so repeating a run gives an independent
repetition: NeRF on clean images 31.01 dB (first run 30.99), NeRF on corrupted images 18.85 dB
(18.89). Files: `results/lego/eval_*.txt`.

The lego experiment is the NeRF-W paper's controlled test: 99 of the 100 training images get a
random color shift and a block of colored stripes pasted over them, and models are scored on
clean test images.

![perturbed training images](results/lego/perturbation_examples.png)

### 2. nerf2mesh reproduces at 800x800

One run of nerf2mesh on lego with its README commands (`results/lego/psnr_lego_800.txt`).

| Lego, 800x800 | Ours | nerf2mesh paper |
|---|---|---|
| PSNR, NeRF volume (stage 0) | 34.38 | 33.66 |
| PSNR, final mesh (stage 1) | 33.09 | 32.07 |
| Chamfer x 10^-3, coarse mesh | 6.77 | 7.15 |
| Chamfer x 10^-3, final mesh | 5.42 | 5.85 |

Every number is slightly better than the paper's; we did not investigate why. The stage 0
PSNR is the one the training command prints, which uses the averaged (EMA) weights; reloading
the checkpoint in test mode uses the raw weights and gives 33.99. The pinned nerf2mesh commit
needs a one-line patch (`nerf2mesh/nerf2mesh_blender_mask.patch`) before it can load the lego
dataset at all.

### 3. Mesh quality on lego: resolution explains the gap

Chamfer distance to the ground-truth mesh, in units of 10^-3 scene units, lower is better.
Protocol of the nerf2mesh authors (see "Protocols" below), N = 250,000 points.

| Mesh | Training images | Chamfer x 10^-3 |
|---|---|---|
| nerf2mesh final mesh, trained by us | 800 px, clean | **5.42** |
| nerf2mesh final mesh, published by its authors (paper: 5.85) | 800 px, clean | 5.80 |
| nerf2mesh coarse mesh, trained by us | 800 px, clean | 6.77 |
| NeRF, marching cubes, trained by us | 200 px, clean | 9.92 |
| NeRF-A, marching cubes, released checkpoint | 200 px, color | 10.42 |
| NeRF-U, marching cubes, released checkpoint | 200 px, occluders | 10.97 |
| NeRF-W, marching cubes, trained by us | 200 px, color + occluders | 11.31 |
| NeRF-W, marching cubes, released checkpoint | 200 px, color + occluders | 11.76 |
| NeRF, marching cubes, trained by us | 200 px, color + occluders | 14.66 |
| nerf2mesh final mesh, trained by us | 200 px, clean | 12.27 |
| nerf2mesh coarse mesh, trained by us | 200 px, clean | 12.77 |

At 800x800 nerf2mesh is clearly the most accurate. Trained at the 200x200 resolution of the
NeRF-W repository's experiments, it is no better than marching cubes on a plain NeRF
(12.27 against 9.92). Most of the gap between the methods in this comparison therefore comes
from image resolution, not from the method. The same holds for images: at 200x200 the
nerf2mesh volume reaches 31.15 dB (`results/lego/psnr_lego_200.txt`) against 30.99 dB for the
nerf_pl NeRF, and its final mesh 28.18 dB.

The corrupted training images damage plain NeRF's geometry far more than NeRF-W's. Against
9.92 for NeRF on clean images, plain NeRF on the corrupted images scores 14.66 and NeRF-W on
the same images 11.31, so NeRF-W recovers about 70% of the loss at this density threshold
(section 4 shows how that share changes with the threshold). Without the
largest-component filter, which removes floaters, plain NeRF scores 15.27 and NeRF-W 11.30.
In the figure below, plain NeRF grows a curtain of false geometry where the occluders were.

Our evaluation reproduces the nerf2mesh paper's published lego number to within 1%
(5.80 against 5.85), which validates the ground truth, the alignment and the metric.
Files: `results/lego/lego_cd_*.txt`.

![lego meshes from the same test cameras](results/lego/lego_mesh_comparison.png)

*Each column is rendered from the same three test cameras with plain shading (no textures).*

Caveats: all runs are single runs; nerf2mesh's settings are tuned for 800x800 images and were
not retuned for 200x200; the two codebases downsample the 200x200 ground-truth images with
different filters (Lanczos in nerf_pl, area averaging in nerf2mesh), so the 200x200 PSNRs are
close to but not exactly like for like; marching-cubes meshes use a 512^3 grid, the largest
connected component and density threshold 20, a free choice that section 4 examines.

### 4. How much does the density threshold matter?

Marching cubes needs a density threshold, and we chose 20. To see how much the mesh result
depends on that choice we extracted every trained model at eight thresholds and scored each
mesh the same way (`mesh_eval/threshold_sweep.sbatch`, `results/lego/lego_threshold_sweep.txt`).

![Chamfer distance against density threshold](results/lego/chamfer_vs_threshold.png)

| Chamfer x 10^-3 at threshold | 5 | 10 | 15 | 20 | 30 | 40 | 60 | 80 |
|---|---|---|---|---|---|---|---|---|
| NeRF, clean images | 16.45 | 13.19 | 11.18 | 9.92 | 8.57 | 7.96 | 7.83 | 8.34 |
| NeRF, color + occluders | 26.21 | 20.47 | 17.15 | 14.66 | 13.34 | 13.66 | 17.85 | 32.84 |
| NeRF-W, color + occluders | 16.91 | 13.89 | 12.25 | 11.31 | 10.59 | 10.99 | 166.22 | 188.29 |
| Lost accuracy recovered by NeRF-W | 95% | 90% | 82% | 71% | 58% | 47% | | |

*Last row: (corrupted NeRF - NeRF-W) / (corrupted NeRF - clean NeRF).*

* **The direction is robust.** NeRF-W beats plain NeRF on the same corrupted images at every
  threshold from 5 to 40.
* **The size is not.** NeRF-W recovers between 47% and 95% of the accuracy that corruption costs
  plain NeRF, 71% at our default of 20. If each model is given its own best threshold
  (7.83, 13.34 and 10.59) the share is 50%.
* **Above 40 the NeRF-W number is an artifact of our post-processing.** At threshold 60 the
  vehicle separates from the base plate, and keeping the largest connected component then
  keeps only the plate: the extraction log shows the kept part ending at z = 0.05 with 495,002
  of 1,084,136 vertices. What is kept is accurate (7.3 toward the ground truth); the error is
  all in the part that was thrown away (325 from the ground truth to the mesh). Scored without
  the filter (`mesh_eval/threshold_raw_check.sbatch`,
  `results/lego/lego_threshold_raw_check.txt`), NeRF-W stays ahead at every threshold:

  | Chamfer x 10^-3, unfiltered mesh, at threshold | 40 | 60 | 80 |
  |---|---|---|---|
  | NeRF, clean images | 7.90 | 7.57 | 8.00 |
  | NeRF, color + occluders | 13.05 | 16.02 | 23.76 |
  | NeRF-W, color + occluders | 10.56 | 12.28 | 15.74 |

  The lesson for the protocol: the largest-component filter removes floaters, which helps
  plain NeRF at threshold 20 (15.27 unfiltered, 14.66 filtered), but it can remove half the
  model when a mesh splits in two.

Why the meshes behave differently: the density each model puts on the true surface. For
200,000 points on the camera-visible ground-truth surface we took the largest static density
within 0.01 scene units (`mesh_eval/density_at_surface.py`,
`results/lego/lego_density_at_surface.txt`).

| Model | Median density at the surface | Surface with density of at least 20 | at least 40 | at least 60 |
|---|---|---|---|---|
| NeRF, clean images | 136 | 98.5% | 94.5% | 87.7% |
| NeRF, color + occluders | 64 | 92.1% | 79.8% | 55.4% |
| NeRF-W, color + occluders | 107 | 94.6% | 84.1% | 74.1% |

Corruption makes plain NeRF much less sure where the surface is. NeRF-W keeps most of that
confidence, which is the same finding as the Chamfer table, measured without marching cubes.

### 5. Meshes colored by their own model

Each vertex of a mesh gets the static color its own network predicts at that point
(`nerfw/color_mesh.py`). The geometry is the evaluated mesh, unchanged. Columns: test image,
NeRF on clean images, NeRF on corrupted images, NeRF-W on corrupted images.

![colored lego meshes turning along the test-camera path](results/animations/lego_meshes_colored.gif)

Plain NeRF has no way to explain an occluder except with geometry and color, and it shows: the
colored stripes of the occluders are baked into its surface as rainbow smears. NeRF-W's mesh,
from the same training images, has clean colors. Still figure:
`results/lego/lego_meshes_colored.png`. The uncolored meshes with the ground truth are in
`results/animations/lego_meshes.gif`, the image renders in `results/animations/lego_renders.gif`.

### 6. Brandenburg Gate: the mesh (qualitative)

Tourist photographs of the Brandenburg Gate (Phototourism), the setting NeRF-W was designed
for. All meshes are rendered from the cameras of held-out photographs.

![Brandenburg Gate: photographs, the NeRF-W mesh and two nerf2mesh meshes from the same cameras](results/brandenburg/brandenburg_comparison.png)

* **NeRF-W** (middle): marching cubes on the static density of the checkpoint released by the
  repository author. The sky is empty and the gate is sharp, with the same rough surface as
  on lego. Transient objects are modelled by a separate head and are not part of this density.
* **nerf2mesh on the photos** (third column): one run by us on the same 760 training
  photographs. nerf2mesh has no appearance embedding and no transient model, so it has to
  explain changing skies and lighting with geometry: the gate is recognizable but coarse, and
  surfaces fill the sky around it. Its held-out image PSNR is 18.7 dB after stage 0 and
  17.8 dB after stage 1.
* **nerf2mesh on NeRF-W renders** (right): the same nerf2mesh settings, trained on the 760
  training views re-rendered by NeRF-W with one fixed appearance and without transient
  objects (`brandenburg/nerfw_render_clean.py`). Letting NeRF-W clean the photographs first
  helps somewhat: the surfaces are smoother and the columns and the quadriga more regular. It
  does not fix the main problem: surfaces still fill the sky, and the gate is far less clean
  than NeRF-W's own marching-cubes mesh. A single run, judged by eye.

This comparison is qualitative and not like for like: the NeRF-W checkpoint was trained by
its author on images downscaled 2x, the nerf2mesh run uses 480x320 crops and its recommended
outdoor settings without tuning, and the NeRF-W mesh is limited to a box around the gate and
its largest connected component while the nerf2mesh mesh is its central cube as exported.
There is no ground-truth mesh for this scene.

The NeRF-W mesh colored by the model, as in section 5, and the paper's main idea made visible:
the rendering changes with the appearance embedding of a dark, a median and a bright training
photograph, while the geometry (right) stays the same.

![photograph, grey mesh and colored mesh from the same cameras](results/brandenburg/brandenburg_colored.png)

![NeRF-W rendered under changing appearance embeddings next to its mesh](results/animations/brandenburg_appearance.gif)

More animations in `results/animations/`:

| File | What it shows |
|---|---|
| `brandenburg_wipe.gif` | a held-out photograph and the mesh from the same camera, with a moving edge between them |
| `brandenburg_colored_arc.gif`, `brandenburg_arc.gif` | the colored and the grey mesh from a swinging camera |
| `brandenburg_relight.gif` | the mesh re-colored under a sequence of appearance embeddings |
| `brandenburg_viewpoints.gif` | the mesh from one real camera after another, with the photograph inset |
| `brandenburg_cameras.gif` | top view: where the training photographs were taken |
| `brandenburg_thresholds.gif` | the surface as the density threshold goes up and down |
| `brandenburg_mesh.gif` | the mesh with the camera moving in |

### 7. Brandenburg Gate: held-out PSNR with the paper's protocol

A held-out photograph has no appearance embedding. The paper's protocol: with the network
frozen, optimise an embedding on the **left half** of the test image, then measure the error
on the **right half**. The nerf_pl repository does not implement this, so we did
(`brandenburg/nerfw_eval_test.py`): a 48-dimensional appearance vector, started from the mean
of the training embeddings, 300 Adam steps at learning rate 0.05 on batches of 4096 rays, the
static scene only. Ten held-out photographs, the split of the NeRF-W project page.

| Model | Image size | PSNR (dB), right half |
|---|---|---|
| Released checkpoint `scale2`, no fitting (mean training embedding) | 1/2 | 11.27 |
| Released checkpoint `scale2`, appearance fitted on the left half | 1/2 | **21.69** |
| Released checkpoint `scale8`, appearance fitted on the left half | 1/8 | 26.38 |
| NeRF-W paper, its own model | 1/2 | 29.08 |
| NeRF-W paper, its plain NeRF baseline | 1/2 | 21.05 |

Files: `results/brandenburg/test_psnr.txt`, `results/brandenburg/test_psnr_scale8.txt`.

* **Fitting the appearance is what makes the evaluation meaningful**: it adds 10 dB.
* **At the paper's image size the released checkpoint is 7.4 dB short of the paper.** It is the
  checkpoint of the repository author, not the paper's model: a smaller network (256 units
  where the paper uses 512) and the repository's own training settings. Its renders and its mesh are clean (section 6), but its PSNR on held-out
  photographs is at the level the paper reports for plain NeRF.
* **The low-resolution checkpoint scores higher, 26.38 dB, but on images of about 130 x 90
  pixels**, which is an easier task and not comparable with the paper's number.
* **The gap is not caused by our fitting.** Fitting five times longer (1500 steps) changes the
  mean by 0.08 dB on the nine images that finished within the job's time limit.
* One more check, to be read with care: 12 training photographs rendered with their own learned
  embeddings, static scene only, reach 19.1 dB (`scale2`) and 19.4 dB (`scale8`) on the right
  half. That is lower than the held-out result, because those embeddings were trained together
  with the transient head and the training photographs contain people, while the held-out
  embeddings are fitted for exactly this static rendering.

Caveats: ten photographs; PSNR only (the paper also reports MS-SSIM and LPIPS); the paper does
not state its optimiser settings for the test-time fit, so ours are a choice.

## Repository layout

```
config.sh            shared settings: pinned versions, paths, cache locations
deploy.sh            copies this repository to <project root>/code on the cluster
external/nerf_pl     submodule, kwea123/nerf_pl @ 2dd2759 (branch nerfw)
external/nerf2mesh   submodule, ashawkey/nerf2mesh @ ec7f930 (one-line patch, see nerf2mesh/)
envs/                environment setup jobs
nerfw/               NeRF-W: training, evaluation, mesh extraction, mesh coloring
gt/                  ground-truth lego mesh from the original Blender scene
mesh_eval/           Chamfer evaluation, threshold sweep, SSIM, renders, figures, animations
nerf2mesh/           nerf2mesh jobs
brandenburg/         Phototourism Brandenburg Gate: mesh, held-out PSNR, animations
results/             the numbers, figures and animations quoted above
```

What is ours and what is upstream: training and image evaluation call the upstream
`train.py` and `eval.py` unchanged. We wrote the job scripts around them and the pieces the
upstream repositories do not provide:

* mesh extraction for the `nerfw` branch (`nerfw/extract_mesh.py`) and mesh coloring
  (`nerfw/color_mesh.py`),
* the ground-truth export (`gt/export_gt_mesh.py`),
* the Chamfer evaluation (`mesh_eval/eval_cd.py`), the threshold analyses and SSIM,
* the paper's test protocol for in-the-wild scenes (`brandenburg/nerfw_eval_test.py`).

## Step-by-step guide

Requirements: a SLURM cluster with NVIDIA GPUs and internet access on compute nodes, `ssh`
access to it, and [`uv`](https://docs.astral.sh/uv/) installed there. The job scripts were
written for Northeastern's Explorer cluster; see "Adapting to another cluster".

Steps 1 to 6 need no training and take about one hour of compute, almost all of it on CPU.

**1. Get the code and deploy it.** On your own machine:

```bash
git clone --recurse-submodules <this repository>
cd <this repository>
bash deploy.sh <ssh-host> '/scratch/$USER/eece7373_nerfw'
```

`deploy.sh` checks that both submodules are at the pinned commits, then copies everything to
`<project root>/code`. All later commands run on the cluster from the project root:

```bash
cd /scratch/$USER/eece7373_nerfw
```

**2. Build the NeRF-W environment and download data** (7 minutes): Python 3.8, torch 1.7.1,
the lego scene and the three released lego checkpoints.

```bash
sbatch code/envs/setup_nerfw.sbatch
```

**3. Evaluate the released checkpoints** (14 minutes on one V100). Expected output in
`runs_pretrained/eval_pretrained_*.txt`: 28.20, 28.50 and 24.86 dB.

```bash
sbatch code/nerfw/eval_released.sbatch
```

**4. Ground-truth lego mesh** (2 minutes): downloads the original Blender scene and Blender,
writes `gt/lego_gt.ply`.

```bash
sbatch code/gt/fetch_and_export.sbatch
```

**5. Meshes** (30 minutes): marching cubes on the checkpoints, and the lego mesh published by
the nerf2mesh authors.

```bash
sbatch code/nerfw/extract_meshes.sbatch
sbatch code/nerf2mesh/fetch_published_lego.sbatch
```

**6. Chamfer distance** (8 to 30 minutes to build the environment the first time, 6 minutes
to evaluate). Expected first line of `results_cd/lego_cd_author_N250000.txt`: `5.80` for the
nerf2mesh mesh.

```bash
sbatch code/envs/setup_mesh_eval.sbatch
sbatch code/mesh_eval/eval_cd.sbatch      # after the setup job has finished
```

**6b. Figure** (3 minutes): every mesh and the ground truth from the same test cameras, in
`renders_lego/`.

```bash
sbatch code/mesh_eval/render_lego.sbatch
```

**6c. nerf2mesh on lego** (optional; 10 minutes of setup on CPU, then 35 to 75 minutes per
run on one GPU). Builds a separate Python 3.10 / torch 2.1 environment, then trains and
evaluates both stages at 800x800 and at 200x200. Test PSNR goes to
`nerf2mesh_runs/psnr_lego_*.txt`; rerun steps 6 and 6b afterwards to score and render the meshes.

```bash
sbatch code/nerf2mesh/setup_nerf2mesh.sbatch
sbatch --job-name=n2m_lego_800 --export=ALL,EXP=lego_800,DOWNSCALE=1 code/nerf2mesh/train_eval.sbatch
sbatch --job-name=n2m_lego_200 --export=ALL,EXP=lego_200,DOWNSCALE=4 code/nerf2mesh/train_eval.sbatch
```

**6d. Figures** (1 minute): assembles the figures of this README into `figures/`.

```bash
sbatch code/mesh_eval/make_figures.sbatch
```

**7. Train (optional, long).** A run takes 6 to 12 hours on one GPU, which can exceed the
8-hour job limit, so the submit script chains two jobs per run and the second resumes from
the last saved epoch. It submits five runs: NeRF on clean images, and NeRF, NeRF-A, NeRF-U and
NeRF-W on the perturbed images. Expected test PSNR: about 30.9 (NeRF, clean), 24.9 (NeRF-W,
perturbed) and 18.9 (NeRF, perturbed); the
repository sets no random seed, so results vary by about 0.1 dB between runs. Afterwards
repeat steps 5 and 6 to add the new models to the mesh table.

```bash
bash code/nerfw/submit_lego_runs.sh
SEEDS="2" bash code/nerfw/submit_lego_runs.sh    # optional: a second, independent set of runs
```

**7b. Analyses of the trained models** (needs step 7; CPU only, 2 to 30 minutes each).

```bash
sbatch code/mesh_eval/threshold_sweep.sbatch      # Chamfer against density threshold, with plot
sbatch code/mesh_eval/threshold_raw_check.sbatch  # the same at high thresholds, without the component filter
sbatch code/mesh_eval/extra_analyses.sbatch       # SSIM of the test renders; density at the true surface
sbatch code/nerfw/color_meshes.sbatch             # colored meshes, figure and GIFs
sbatch code/mesh_eval/make_animations.sbatch      # lego_renders.gif, lego_meshes.gif
```

Text results go to `results_cd/`, figures and GIFs to `figures/`.

**8. Brandenburg Gate** (7 minutes to download 4.3 GB, 10 minutes for the mesh and renders).
Outputs are in `brandenburg_out/`: meshes, and `renders/` with the mesh seen from the cameras
of held-out photographs.

```bash
sbatch code/brandenburg/fetch_data.sbatch
sbatch code/brandenburg/nerfw_mesh.sbatch   # after the download has finished
```

**8a. Held-out PSNR with the paper's protocol** (11 minutes on one GPU). Fits an appearance
embedding on the left half of each of the ten held-out photographs and scores the right half.
Expected last line of `brandenburg_out/test_eval/test_psnr.txt`:
`MEAN over 10 images: no fit 11.27, fitted 21.69`.

```bash
sbatch code/brandenburg/nerfw_eval_test.sbatch
```

Options are passed as environment variables, for example the released lower-resolution
checkpoint, with a check on 12 training photographs:

```bash
sbatch --export=ALL,CKPT=pretrained/nerfw_branden/scale8_epoch.19.ckpt,DOWNSCALE=8,OUT_NAME=test_eval_scale8,TRAIN_CHECK=12 code/brandenburg/nerfw_eval_test.sbatch
```

**8c. Brandenburg animations** (6 minutes on CPU; the appearance sweep needs a GPU for
6 minutes and the small training-photo copies from step 8b's first job). Rerun
`code/nerfw/color_meshes.sbatch` afterwards for the colored Brandenburg mesh.

```bash
sbatch code/brandenburg/make_gifs.sbatch
sbatch code/brandenburg/appearance_sweep.sbatch   # after make_gifs has finished
```

**8b. nerf2mesh on the Brandenburg Gate** (optional; needs the environment of step 6c; about
40 minutes on one GPU). Prepares the photographs (common size, matching COLMAP model),
trains both stages, then moves the meshes into the NeRF-W frame and renders them from the
same cameras. Run the three jobs in this order, each after the previous one has finished.

```bash
sbatch code/brandenburg/n2m_prepare_data.sbatch
sbatch code/brandenburg/n2m_train.sbatch
sbatch code/brandenburg/n2m_export_render.sbatch
```

To train nerf2mesh on NeRF-W renders instead of the photographs (fourth column of the figure):
re-render the training views with NeRF-W (about 30 minutes on two GPUs), then train and
export with `RUN=nerfw` (about 3 hours on one GPU), and rebuild the figure.

```bash
sbatch --export=ALL,SHARD=0,N_SHARDS=2 code/brandenburg/nerfw_render_clean.sbatch
sbatch --export=ALL,SHARD=1,N_SHARDS=2 code/brandenburg/nerfw_render_clean.sbatch
sbatch --export=ALL,RUN=nerfw code/brandenburg/n2m_train.sbatch          # after both render jobs
sbatch --export=ALL,RUN=nerfw code/brandenburg/n2m_export_render.sbatch  # after training
sbatch code/mesh_eval/make_figures.sbatch
```

Logs of every job are in `logs/`. Each log starts with the deployed versions of this
repository and of both submodules.

### Was this guide tested?

Yes. Steps 2 to 6 were run from an empty directory using only these scripts. The released
checkpoint PSNRs, the ground-truth mesh (byte for byte) and the Chamfer table all came out
identical to our original results. Not repeated in that test: training (step 7), and the nerf2mesh steps
(6c and 8b), whose job scripts produced the results above but whose setup script was put into
its final form after the environment had been built. The later additions (steps 7b, 8a and 8c)
were each run once with the scripts in this repository, which is how the results above were
produced; they were not repeated from an empty directory.

## Protocols

**PSNR.** Both codebases use the same definition: PSNR per image, averaged over the 200 test
images, on a white background. They differ in resolution. The nerf_pl lego experiments
train and evaluate at 200x200 (the ground truth is the 800x800 image downsampled with a
Lanczos filter), nerf2mesh at 800x800. Numbers at different resolutions are not comparable.

**Chamfer distance.** `mesh_eval/eval_cd.py` follows the script the nerf2mesh author posted
in [issue #46](https://github.com/ashawkey/nerf2mesh/issues/46):

1. Rays are cast from all 200 test cameras (800x800) onto each mesh; only the first hit
   points are kept. This matters because the ground-truth lego is built from separate
   bricks with interior faces.
2. N points are drawn from those hits, the same number per camera.
3. Chamfer = (mean distance prediction to ground truth + mean distance ground truth to
   prediction) / 2, unsquared, in scene units.

Two things we found while validating it:

* The nerf2mesh paper's text says 2.5 M points, but its lego value (5.85 x 10^-3) is
  reproduced with the script's default of **250,000** points (5.80). With 2.5 M points the
  same mesh scores 4.07. Chamfer distance falls as the sampling gets denser, so the point
  count must always be stated with the number.
* The original script normalises each mesh to a unit box before ray casting without
  transforming the rays. `--mode author` reproduces this; `--mode exact` does not. The
  difference is 1 to 3%.

**Ground truth.** As the nerf2mesh authors did, we export the original Blender scene. The
NeRF authors' download link is dead; we use a community re-upload of the same files
([bmild/nerf issue #198](https://github.com/bmild/nerf/issues/198)), pinned by SHA-256 in
`config.sh`, and open it with script execution disabled. The exported mesh is in the
dataset's world frame; its bounds match the nerf2mesh mesh to within 0.01 scene units in x,
in y and at the top (the underside of the base plate differs).

**Mesh extraction from NeRF-W.** Marching cubes over the static density of the fine model
on a regular grid, then the largest connected component. The transient head is ignored.

## What does not match the paper

* The NeRF-W paper's main results are on Phototourism scenes with PSNR, MS-SSIM and LPIPS,
  using an evaluation that optimises appearance embeddings on half of each test image. The
  nerf_pl repository does not implement that evaluation. We implemented it for PSNR
  (section 7); the released Brandenburg checkpoint reaches 21.69 dB where the paper reports
  29.08 for its own model. We did not train a Phototourism model ourselves.
* We did not check that the repository's color and occluder perturbations are identical to
  the paper's. We report PSNR and single-scale SSIM, not MS-SSIM or LPIPS.
* The released NeRF-U checkpoint evaluates to 28.50 dB here, 0.10 dB below the 28.60 in the
  repository's release notes. We did not find the cause.

## Adapting to another cluster

* `#SBATCH` lines name Explorer's partitions (`short`, `gpu`, `gpu-short`).
* `nerfw/*.sbatch` exclude nodes `d[4052-4055]`: these are H200 GPUs, too new for
  torch 1.7.1+cu110, which supports V100, A100 and T4.
* `config.sh` keeps every cache inside the project root, because home quotas are small.
* Environment setup runs as jobs because Explorer's login nodes kill package installs.

## Credits and licenses

* NeRF in the Wild: Martin-Brualla et al., CVPR 2021. Implementation:
  [kwea123/nerf_pl](https://github.com/kwea123/nerf_pl).
* nerf2mesh: Tang et al., ICCV 2023. [ashawkey/nerf2mesh](https://github.com/ashawkey/nerf2mesh).
* Lego scene: NeRF synthetic dataset (Mildenhall et al.); model by Blend Swap user
  Heinzelnisse, CC BY.
* Brandenburg Gate images: Image Matching Challenge 2020 Phototourism release; train/test
  split from the NeRF-W project page.
