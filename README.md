# Measuring “Nigiwai” From Pedestrian Movement

[![IEEE Access](https://img.shields.io/badge/IEEE_Access-10.1109%2FACCESS.2021.3056698-00629B)](https://doi.org/10.1109/ACCESS.2021.3056698)
[![Web Demo](https://img.shields.io/badge/GitHub_Pages-Interactive_Demo-0ea5e9)](https://shizuo-kaji.github.io/Nigiwai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Companion code and interactive visualization for quantifying commercial and urban bustle (*Nigiwai*, 賑わい) from pedestrian trajectories and people-flow time series. Unlike conventional density counts, which cannot distinguish active engagement from commuter congestion, these indicators incorporate relative kinematics, directional/speed randomness, and velocity vector-field structure.

---

## Interactive Web Demo (GitHub Pages)

The primary interface runs directly in the browser without installing Python:

- **Web Demo:** **https://shizuo-kaji.github.io/Nigiwai/**

All computations execute locally in the browser (with an **English / 日本語** switch). Researchers can:
- Compare **Shopping vs. Passing** scenarios side-by-side (including the **Shopping-100 vs. Passing-700** 7× crowd density benchmark and the public **MOT16-04** street dataset).
- Adjust hyperparameters ($W_v, W_d, \alpha, \beta$), switch to the pure density baseline ($W_v = \infty$), inject mis-detection and ID-switch tracking noise, click the floorplan to place custom shop ROI probes, or run an in-browser pedestrian crowd simulation.
- Drag and drop local Vadere (`postvis.traj` / `.txt`) or tracking `.csv` files for immediate visual inspection (no data are uploaded to any server).
- Inspect complex unit-circle velocity phasors ($T = e^{\mathrm{i}\theta}$, $T^2 = e^{2\mathrm{i}\theta}$), Gaussian RBF velocity fields ($|\operatorname{curl}\mathbf{u}|$, $\operatorname{div}\mathbf{u}$), and daily footfall smoothing, early-day forecasting, anomaly detection, and VAR Granger causality.

To serve the web demo locally:
```bash
python -m http.server 8000 -d docs
```

---

## Method & System Scheme

![Overview of the Nigiwai analysis scheme](docs/assets/scheme.svg)

This repository consolidates four complementary methods developed in the Kyushu University COI people-flow project:

| Module | Mathematical Basis | Purpose |
|---|---|---|
| **A. Pairwise Kinematic Nigiwai**<br>(`nigiwai.kinematics`) | Exponential distance decay $\exp(-\tilde{d}_{ij}/W_d)$ weighted by inverse relative speed $(\tilde{v}_{ij}/W_v + 1)^{-2}$ (*IEEE Access* 2021; Patent JP 7050356 B1) | Evaluates local bustle contribution of each pedestrian and shop ROI, separating browsing/group walking from dense passing traffic |
| **B. Velocity Randomness**<br>(`nigiwai.randomness`) | Trigonometric circular moments $R_1, R_2$ of unit velocity phasors $T_{i,t} \in S^1$ and normalized speed entropy $R_v$ (Patent JP 7099771 B1) | $O(N)$ bustle estimation requiring neither pairwise distances nor long-term persistent tracking IDs (suitable for privacy-preserving sub-sampled sensors) |
| **C. RBF Velocity Field**<br>(`nigiwai.vectorfield`) | Localized sparse Gaussian RBF interpolation $\mathbf{u}(x, y)$ with analytical $\nabla\times\mathbf{u}$ and $\nabla\cdot\mathbf{u}$ | Extracts continuous 2D rotational activity ($|\operatorname{curl}\mathbf{u}|$) and gathering/dispersal zones ($\operatorname{div}\mathbf{u}$) from sparse tracks |
| **D. Macro Flow Time Series**<br>(`nigiwai.timeseries`) | KDE / GMM / Savitzky–Golay / FFT curve smoothing, morning-to-full-day regression, PCA & symmetric-KL MDS + LOF, and VAR($p$) Granger F-tests | Multi-month daily footfall profiling, early-day curve prediction, event/weather anomaly detection, and causal lag testing |

---

## Python Package & Command-Line Usage

For batch processing, camera homography projection, publication figures, and MP4 video overlays, a standard `pyproject.toml` package (`Python >= 3.10`) is provided under [`src/nigiwai/`](./src/nigiwai/).

### Installation

```bash
# Core package (NumPy, SciPy, Pandas, Matplotlib)
pip install -e .

# With scikit-learn (ML forecasting / GMM / MDS / LOF) and OpenCV (MP4 video overlays)
pip install -e ".[all]"
```

### CLI Commands

```bash
# 1. Pairwise Kinematic Nigiwai on Vadere trajectory or MOT16-04 CSV (+ optional MP4 overlay)
nigiwai kinematics -i data/vadere/shopping_100.txt --scale 10 --w-d 4.0 --w-v 0.01 --roi-grid 24 40
nigiwai kinematics -i data/mot16/MOT16-04.csv -v data/mot16/MOT16-04.mp4 --w-d 0.8 --w-v 0.1

# 2. Velocity-Randomness Nigiwai (circular moments + speed entropy)
nigiwai randomness -i data/vadere/ratio_twoway/ratio_080.txt.gz --window 10

# 3. Sparse Gaussian RBF Velocity Vector Field (curl & divergence)
nigiwai vectorfield -i data/mot16/MOT16-04.csv --frame 200

# 4. Macro People-Flow Synthetic Time-Series Benchmark & Granger Causality
nigiwai timeseries -o output/macro

# 5. Project raw camera bounding boxes to ground-plane coordinates via 4-point homography
nigiwai project -i raw_detections.csv -o projected.csv --src-quad 198 675 754 379 405 1550 1470 523

# 6. Serve the interactive web demo locally
nigiwai serve
```

### Python API

```python
import nigiwai as ng

traj = ng.load_vadere("data/vadere/shopping_100.txt", scale=10.0, frame_step=0.5)
rois = ng.make_roi_grid((300.0, 500.0), nx=24, ny=40)

params = ng.KinematicsParams(w_d=4.0, w_v=0.01, alpha=0.9, beta=0.9)
res = ng.compute_kinematic_nigiwai(traj, params, roi_xy=rois, eval_slice=(200, 300))
den = ng.compute_density_baseline(traj, params, roi_xy=rois, eval_slice=(200, 300))

print(f"Global Pedestrian Nigiwai: {res.global_ped_score:.3f}")
print(f"Global ROI Nigiwai:        {res.global_roi_score:.4f}")

# Velocity-Randomness Nigiwai & RBF Velocity Vector Field
rand_res = ng.compute_randomness_nigiwai(traj, ng.RandomnessParams(window=10))
vf = ng.vector_field_from_trajectory(traj, frame=120, kernel_const=0.02)
```

---

## Included Datasets

All datasets in [`data/`](./data/) and [`docs/data/`](./docs/data/) consist strictly of **synthetic simulations** ([Vadere](https://www.vadere.org/) Optimal Steps crowd simulator scenarios and synthetic Poisson footfall series) and the publicly released **[MOT16-04](https://motchallenge.net/data/MOT16/)** multi-object tracking benchmark. No private or unpublished field surveillance data are included. See [`data/README.md`](./data/README.md) for file schemas.

---

## Citation

If you use these methods or code in your research, please cite:

> M. A. Abdelwahab, S. Kaji, M. Hori, S. Takano, Y. Arakawa, and R. Taniguchi, “Measuring ‘Nigiwai’ From Pedestrian Movement,” *IEEE Access*, vol. 9, pp. 24859–24871, 2021, doi: [10.1109/ACCESS.2021.3056698](https://doi.org/10.1109/ACCESS.2021.3056698).

```bibtex
@article{abdelwahab2021measuring,
  author  = {Abdelwahab, Mohamed A. and Kaji, Shizuo and Hori, Maiya
             and Takano, Shigeru and Arakawa, Yutaka and Taniguchi, Rin-ichiro},
  title   = {Measuring ``Nigiwai'' From Pedestrian Movement},
  journal = {IEEE Access},
  volume  = {9},
  pages   = {24859--24871},
  year    = {2021},
  doi     = {10.1109/ACCESS.2021.3056698}
}
```

Related patents: Japanese Patent No. **7050356** (Pairwise Kinematic Nigiwai) and Japanese Patent No. **7099771** (Velocity-Randomness Nigiwai).

---

## Acknowledgments

- This research was supported by the Japan Science and Technology Agency (JST) through its Center of Innovation (COI) Program under Grant **JPMJCE1318**, and received the **37th Telecom Interdisciplinary Research Award** (*第37回電気通信普及財団賞 テレコム学際研究賞*) from The Telecommunications Advancement Foundation.
- Consolidation and modernization of the research codebase, documentation, and interactive GitHub Pages visualization were carried out with the assistance of **Google Gemini**.
