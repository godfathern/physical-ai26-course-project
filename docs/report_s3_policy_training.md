# 3. Policy Training

> Draft for the group report, Section 3 (per spec §6.3). Task: Toy Blocks Collection.
> Every number below was read back from the `train_config.json` stored inside the
> corresponding checkpoint, not from the command lines we typed, so what is written
> here is what the runs actually used.

## 3.1 Model Architecture

We trained two architectures from the LeRobot ecosystem: **Diffusion Policy** as our
primary model and **ACT (Action Chunking Transformer)** as a comparison. Neither
architecture was modified; all our design effort went into the data and the training
configuration, so the comparison between runs stays attributable to those.

### Diffusion Policy (primary)

Diffusion Policy treats action prediction as conditional denoising. At each control
step the model observes a short history of frames, draws a Gaussian noise sample of
shape (`horizon`, `action_dim`), and iteratively denoises it into an action sequence
conditioned on the observation features. We selected it as the primary model because
the task is multi-modal: three blocks may be picked in any order, and a policy trained
with a unimodal regression loss tends to average those alternatives into a trajectory
that commits to none of them.

| Component | Setting |
|---|---|
| Vision backbone | ResNet-18, one shared encoder across both cameras (`use_separate_rgb_encoder_per_camera: false`) |
| Camera inputs | `observation.images.wrist`, `observation.images.front`, both 480 × 640 × 3 |
| Proprioception | `observation.state`, 9-D |
| Action space | 8-D (7 arm joints + gripper) |
| Denoiser | Conditional UNet-1D, `down_dims` = [512, 1024, 2048] |
| Diffusion-step embedding | 128-D |
| Noise scheduler | DDPM, `squaredcos_cap_v2` beta schedule |
| Training diffusion steps | 100 |
| Observation history (`n_obs_steps`) | 2 |
| Prediction horizon (`horizon`) | 16 |
| Executed actions per inference (`n_action_steps`) | 8 |
| Image cropping | none (`crop_shape: null`) |

The last three rows are coupled and worth stating explicitly, because they define the
control loop rather than the network. The model predicts `horizon` = 16 actions from
`n_obs_steps` = 2 observed frames, then executes the first `n_action_steps` = 8 of them
open-loop before observing again. The policy therefore runs inference once every 8
simulation steps, not every step. LeRobot keeps actions
`[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps]` of the predicted horizon, which
caps `n_action_steps` at `horizon - n_obs_steps + 1` = 15 for this checkpoint.

### ACT (comparison)

| Component | Setting |
|---|---|
| Structure | CVAE with a transformer encoder-decoder (`use_vae: true`) |
| Vision backbone | ResNet-18 |
| Model width / heads | `dim_model` 512, 8 heads |
| Layers | 4 encoder, 1 decoder |
| Chunk size | 100 |
| Executed actions per inference | 100 (full chunk, open-loop) |
| Observation history | 1 frame |
| KL weight | 10.0 |
| Temporal ensembling | off |

The contrast that matters for our results is the open-loop interval: ACT commits to
100 actions per inference against Diffusion Policy's 8. At 60 fps that is 1.67 s of
blind execution versus 0.13 s.

## 3.2 Training Procedure

### Starting point

**No policy was initialised from pretrained policy weights.** No run started from a
pretrained policy checkpoint and no run was a fine-tune: every stored `train_config.json`
records `pretrained_path: null` and `resume: false`. The one pretrained component is the
vision backbone, and it differs between the two architectures because we kept LeRobot's
defaults: ACT's ResNet-18 is initialised from ImageNet (`IMAGENET1K_V1`), while Diffusion
Policy's ResNet-18 starts from random weights. The two also normalise state and action
differently (ACT: mean/std; Diffusion Policy: min/max). Any comparison between the two
architectures therefore also compares these defaults, not the policy class alone.

### Datasets

| Dataset | Episodes | Frames | Collection ranges |
|---|---|---|---|
| `toy_v1` | 54 | 130,950 | repository defaults ("before") |
| `toy_aligned_v1` | 60 | 145,500 | aligned to the graded evaluation area ("after") |

Both were collected at 60 fps with the scripted state machine on the Franka Panda; every
demonstration in both sets is a fixed-length recording of 2,425 frames that ends with all
three blocks released in the box. They differ in the randomization they were collected
under. `toy_v1` used the course's default collection config; `toy_aligned_v1` used our
variant that copies every randomized factor from the graded evaluation file:

| Factor | `toy_v1` (default collection config) | `toy_aligned_v1` (= graded evaluation) |
|---|---|---|
| Green / blue / red start (x, y) | (3.25, 0.95) / (3.40, 0.80) / (3.50, 0.90), each ±5 cm | (3.45, 0.82) / (3.33, 0.82) / (3.39, 0.72), each ±3 cm |
| Light intensity | 4,500–5,500 | 2,500–8,000 |
| Light colour temperature (K) | 5,300–5,900 | 3,000–6,500 |

The repository's coverage check (`scripts/store.py compare`) places none of the 20 graded
evaluation episodes inside `toy_v1`'s coverage (green and red start areas 0% covered, blue
35%), and all 20 inside `toy_aligned_v1`'s. Because block positions and lighting changed
together, and the two are separate collections, a before/after comparison measures the effect
of switching to evaluation-aligned data as a whole; it does not isolate any single factor.
Section 4 reports that comparison.

### Hyperparameters

| Parameter | Value | Where it comes from |
|---|---|---|
| Optimiser | Adam (`betas` = [0.95, 0.999], `eps` = 1 × 10⁻⁸) | LeRobot default for Diffusion Policy |
| Learning rate | 1 × 10⁻⁴ | LeRobot default |
| Weight decay | 1 × 10⁻⁶ | LeRobot default |
| LR schedule | cosine, 500 warmup steps | LeRobot default |
| Gradient clipping | norm 10.0 | LeRobot default |
| Batch size | 8 | Our choice — see below |
| Training steps | 200,000 | Our choice — see below |
| Seed | 1000 | Our choice, fixed across runs so comparisons are paired |
| Image augmentation | off by default | Enabled only in the `_aug` variants |
| Dataloader workers | 2 | Our choice; the machine is shared |

Two values are ours rather than defaults, and both were chosen for comparability rather
than for peak performance:

**Batch size 8.** Several runs share a GPU with the rest of the group's work, so each
training job is capped at 16 GB of system memory. Batch size 8 fits that budget with
room for the two 480 × 640 camera streams. We trained one variant at batch size 16 to
check whether the small batch was limiting us; that comparison is in Section 4.

**200,000 steps.** Our first policies ran 100,000 steps. Because the loss was still
decreasing, we doubled the budget and kept both lengths so the effect of training
duration is measurable instead of assumed. Comparing a 200k-step Diffusion Policy against
a 100k-step ACT confounds architecture with training budget, so we also trained ACT at
200k (`act_toy_long`); Section 4 states for every comparison whether the step counts
match.

### Training variants

We trained one factor at a time, holding the others fixed, so that each comparison has
a single explanation:

| Run | Architecture | Dataset | Steps | Varied factor |
|---|---|---|---|---|
| `diff_toy_before` | Diffusion | `toy_v1` | 100k | baseline (before) |
| `diff_toy_after` | Diffusion | `toy_aligned_v1` | 100k | baseline (after) |
| `diff_toy_before_long` | Diffusion | `toy_v1` | 200k | training budget |
| `diff_toy_long` | Diffusion | `toy_aligned_v1` | 200k | **main model** |
| `act_toy_before` / `act_toy_after` | ACT | both | 100k | architecture |
| `act_toy_long` | ACT | `toy_aligned_v1` | 200k | architecture, budget-matched |
| `diff_toy_aug` | Diffusion | `toy_aligned_v1` | 200k | image augmentation |
| `diff_toy_before_aug` | Diffusion | `toy_v1` | 200k | augmentation × dataset |
| `diff_toy_b16` | Diffusion | `toy_aligned_v1` | 200k | batch size 16 |
| `diff_toy_h32` | Diffusion | `toy_aligned_v1` | 200k | horizon 32 / 16 executed |
| `diff_toy_seed2`, `diff_toy_seed3` | Diffusion | `toy_aligned_v1` | 200k | seed (run-to-run spread) |

The two extra seeds exist because a single training run gives no sense of how much of a
difference between two policies is just noise. Reporting a gap between two
configurations is only meaningful against the spread we see between seeds of the same
configuration.

### Rollout-time configuration

One setting is deliberately *not* fixed at training time. `n_action_steps` can be
overridden when the policy is deployed (`--policy_action_horizon`), because it changes
only how many predicted actions are executed before the next observation, not the
weights. This lets us measure the open-loop interval's effect on one checkpoint instead
of retraining per value, and it is why the same checkpoint appears in Section 4 under
several horizons.

### Compute

Training ran on NVIDIA RTX A6000 GPUs, one policy per GPU, with each job limited to
16 GB of system memory because the machines are shared. Measured throughput with
several jobs running concurrently: Diffusion Policy 2.1 steps/s, so a 200,000-step run
takes about 27 hours; ACT 3.0 steps/s under the same load, about 18 hours. Policy
evaluation runs on a separate machine, because the simulator and the trainers otherwise
compete for the same GPUs.
