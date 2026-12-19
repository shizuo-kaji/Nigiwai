# Public & Synthetic Datasets (`data/`)

All datasets included in this repository are **either 100% synthetic simulations or established public benchmarks**. No private or unpublished real-world camera/sensor records are included.

## Directory Structure

### 1. `vadere/` — Crowd Simulation Trajectories ([Vadere](https://www.vadere.org/) Optimal Steps Model)
- `shopping_100.txt` / `passing_700.txt` (+ `.png`, `.jpg`): Circular shopping street comparing 100 shoppers against 700 passersby (Abdelwahab, Kaji et al., *IEEE Access* 2021, Section IV-B, Table 1, Figs. 5, 8–10, 13).
- `Shopping_circulate_fix.txt` / `Passing_circulate_fix.txt`: Equal pedestrian count comparison over 300 frames (Figs. 6–7).
- `twoShops_btw.txt`, `twoShops_btw_ROI.txt`, `oneShop_ROI.txt`, `OnlyPassing_ROI.txt`, `OnlyPassing_double.txt`, `Passing_congestion_ROI.txt`, `2Ped.txt`: Corridor scenarios with embedded shop ROIs and bidirectional flows.
- `supermarket.txt` (+ `.png`): Indoor supermarket layout adapted from Kleinmeier et al. (2019) (Fig. 12).
- `ratio_twoway/ratio_{000,020,050,080,100}.txt.gz`: Two-way shopping street sweeps with 0%, 20%, 50%, 80%, and 100% shopper ratios for evaluating Velocity-Randomness Nigiwai (Patent JP 7099771 B1, Fig. 4).
- `scenarios/*.scenario`: Original Vadere JSON scenario definitions containing exact obstacle, source, and shop target geometries.

### 2. `mot16/` — Public Multi-Object Tracking Benchmark
- `MOT16-04.csv` & `MOT16-04.mp4`: Pedestrian trajectories detected via YOLOv4 (`frame_id, pedestrianId, X, Y, W, H, conf, Xt, Yt`) on the public [MOT16-04 benchmark](https://motchallenge.net/data/MOT16/) (Milan et al., 2016), used in *IEEE Access* 2021 Section IV-D (Figs. 14–16).

### 3. `synthetic_flow/` — 100% Synthetic Macro People-Flow Time Series
- `daily_summary_synthetic.csv`: 120-day synthetic daily footfall summary (`flow_in`, `flow_out`, `flow_stay`) paired with a synthetic leading `exogenous_index` and labeled festival/storm anomaly days.
- `intraday_10min_synthetic.csv`: 120 × 144 ten-minute count matrix demonstrating KDE/GMM/Savitzky–Golay/FFT smoothing, early-day curve forecasting, PCA/KL-MDS + LOF anomaly detection, and VAR Granger causality.
