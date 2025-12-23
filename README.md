# 3D Pathology Navigation as a Reinforcement-Learning Environment (PPO + 3D POMDP) — Public Demo

## Data
https://datadryad.org/dataset/doi%3A10.5061/dryad.pk0p2ngwn  Prostate_cancer_.zip

This notebook turns a **3D pathology z-stack** (FLU + SHG) into an **interactive RL environment** where an agent learns to *navigate, zoom, optionally acquire extra modality, and decide when to stop + triage* under a limited budget.

- **Environment:** 3D tissue volume as a **POMDP** (agent only sees a small local view at each step)
- **Agent:** PPO (Stable-Baselines3) with a 3D-CNN feature extractor
- **Observation:** FLU is always visible; SHG is only visible if the agent requests it (costly)
- **Control:** move in **x/y/z**, change **zoom**, request **SHG**, and **STOP + triage decision**

> **Privacy note:** This public demo does **not** ship real clinical labels/annotations. Any “ground truth” naming in code refers to **demo-only internal reference values** computed inside the notebook to illustrate reward scaling and visualization.

---

## Repo contents
- `RL-based Navigation and Triage in 3D Pathology Volumes (Small Demo).ipynb` — end-to-end demo: load → build env → train PPO → rollout → interactive 3D visualization

---

## What this demo is showing (core idea)
A 3D biopsy is treated like a **world the agent can explore**:
- The agent is *not* given the full volume.
- At each step it receives only a **local K-slice slab** (a small 3D “glimpse”) around its current (x, y, z) position.
- The agent’s goal is to **find high-evidence regions quickly** and **stop only when it has enough evidence**, while paying penalties for unnecessary steps and expensive modality requests.

---

## Data format expected
The notebook expects per-sample folders like;
Prostate_cancer_unzipped/
2/
Fluorescence/
C1_1.jpg
C1_2.jpg
SHG/
C2_1.jpg
C2_2.jpg

Default path assumption (Colab-style):
- `/content/Prostate_cancer_unzipped/{SAMPLE_ID}`

---

## How the 3D volume becomes an RL environment

### 1) Tissue extraction (making the “playable area”)
The notebook first builds a **tissue mask** from FLU:
- max-intensity projection (MIP) → blur → Otsu threshold
- keep largest connected component + morphological cleanup
- crop the volume to the tissue bounding box

Result:
- smaller, cleaner 3D volume (less background)
- a valid “tissue region” the agent can navigate within

---

### 2) Partial observability via local slabs (what the agent sees)
At any location (x, y, z), the agent observes only:
- a **K-slice slab** centered at z (e.g., K=5 slices)
- each slice is a **square crop** whose size depends on zoom, then resized to a fixed model input size

**Zoomed observation = “camera FOV”**
- zoom controls the crop size: `ZOOM_SIZES = (32, 64, 128)`
- each observation is resized to `OUT_SIZE = 64` for the neural network

This is how the 3D pathology image is converted into a **step-by-step sensor stream**.

---

### 3) Agent controls (movement, zoom, modality request, stop)
The environment exposes a discrete action vector:

`[move_x, move_y, move_z, zoom_change, request_shg, stop, triage_decision]`

#### Movement
- `move_x, move_y, move_z ∈ {0,1,2}` → mapped to `{-1,0,+1}`
- movement step size depends on zoom level:
  - XY step scales: `STEP_SCALES = (32, 64, 128)`
  - Z step scales: `Z_STEP_SCALES = (2, 4, 6)`

This makes navigation **truly 3D**: the agent can traverse across slices, not just XY.

#### Zoom
- `zoom_change ∈ {0,1,2}` → mapped to `{-1,0,+1}`
- changes the observation crop size (like zooming a microscope)

#### Optional modality acquisition (SHG)
- `request_shg ∈ {0,1}`
- if `1`, the agent receives SHG slab (non-zero); otherwise SHG channel is zeros
- requesting SHG has an explicit **cost** (`SHG_COST`) to simulate expensive assays

#### Stop + triage
- `stop ∈ {0,1}` can terminate an episode only after `MIN_STOP_STEPS`
- `triage_decision ∈ {0,1}` is the agent’s final output when it stops (demo wiring; not clinical)

---

## What “ground truth” means in THIS demo (no real labels)
There are **no external clinical ground-truth labels** in this public notebook.

Instead, the code uses **internal reference values** computed from the volume to demonstrate:
- “best region in the whole volume” reference
- evidence-normalized stopping behavior

### A) `GLOBAL_TRUE_MAX` and `GLOBAL_TRUE_POS` (global reference ROI)
Before training, the notebook performs a **coarse stride scan** over tissue:
- it scores many candidate locations using a simple FLU+SHG intensity-based score
- keeps the best:
  - `GLOBAL_TRUE_MAX`: best score found
  - `GLOBAL_TRUE_POS`: its (x, y, z) position

Used for:
- **normalizing stop evidence**: `evidence_ratio = best_obs_score / GLOBAL_TRUE_MAX`
- **plotting a “reference best ROI” marker** in the 3D visualization

### B) `true_score` vs `obs_score` (logging / optional shaping)
At each visited location:
- `obs_score` uses only what the agent is allowed to see (FLU always; SHG only if requested)
- `true_score` is computed using FLU+SHG at the same location (full info) for debugging/analysis

These are simple demo scores (mean/std-based), not pathology labels.

---

## Reward design (what the agent is optimized for)
The reward combines:

1) **Evidence term (FLU-based)**  
A simple FLU intensity statistic acts as a lightweight “evidence” signal.

2) **Efficiency penalties**  
Costs per:
- step
- movement / zoom changes
- SHG request (more expensive)
- invalid/background moves (penalty)

3) **Novelty / anti-revisit**  
Encourages exploring new regions; penalizes revisiting the same coarse grid cell.

4) **Delta-based ROI shaping**  
Rewards only when the agent improves its **best-so-far evidence** (not every step).

5) **Stop reward scaled by evidence ratio**  
Stopping is allowed only when the agent’s best observed evidence is high enough:
- evidence ratio is compared against `EVIDENCE_TARGET`
- discourages trivial “stop ASAP” behavior

> The stop+triage logic is intentionally minimal in this public demo and should be replaced by real labels/targets in a private/clinical version.

---

## Model (PPO policy network)
- PPO from Stable-Baselines3 (`MultiInputPolicy`)
- Custom feature extractor:
  - **3D CNN** over (FLU + SHG) slabs
  - small MLP over meta features (position/time/can_stop/best_score history)
  - fused embedding for PPO

---

## End-to-end pipeline (what you’ll see when running)
1. Load FLU & SHG z-stacks
2. Build tissue mask and crop volume
3. Build local slab observation functions
4. Precompute global reference ROI (`GLOBAL_TRUE_*`)
5. Create the Gymnasium environment (3D POMDP)
6. Train PPO for a small number of timesteps (demo scale)
7. Roll out one episode (up to 50 steps)
8. Render an interactive **Plotly 3D** scene:
   - tissue shell (mesh)
   - FLU nuclei-like points
   - SHG bright points
   - agent trajectory (line + markers)
   - markers for SHG-request steps
   - global reference best ROI marker

---


## How to run (Colab recommended)
Install deps (already in the notebook):
```bash
pip install "stable-baselines3>=2.0.0" gymnasium scikit-image plotly pillow
