# PoseOptical-Edge

**Unsupervised device–edge collaborative fall detection with image-free skeletal telemetry**

PoseOptical-Edge detects falls in the home with a camera node (Jetson Orin Nano) and a home gateway (Jetson AGX Orin) that exchange skeletons over MQTT instead of video. It is trained on normal activity only: no fall label is used for training or calibration.

- **Flow-Propagated Pose (FPP).** The pose network runs on every *k_d*-th frame, and Lucas–Kanade optical flow carries the keypoints through the frames in between.
- **Cross-modal state-space mapper (CM-SSM).** A 36,930-parameter streaming model learns how body pose and body motion predict each other, and scores a frame as a fall when this relation breaks. It uses past frames only.
- **Two conformal thresholds.** The node decides clear windows itself and sends only uncertain ones to the gateway for verification. The thresholds bound how often it offloads and how often it raises a false alarm.

This repository contains the code, the checkpoints, the result files, and the device measurements for the **Le2i** fall dataset.

![Method overview](docs/overview.png)

---

## Le2i results at a glance

| | Value |
|---|---|
| Frame-level AUROC, full scorer (3 seeds) | **97.79 ± 0.20 %** |
| Frame-level AUROC, CM-SSM alone (3 seeds) | 97.11 ± 0.26 % |
| Video-level accuracy, full scorer (α = 0.1) | 92.64 % (recall 96.05 %, specificity 66.67 %) |
| Event recall, node + gateway (simulation, 3 seeds) | 90.4 % (node alone 81.6 %) |
| Event recall, real-time replay on the two Jetsons (2 runs) | 82.2 % (65/76 and 60/76 falls) |
| Node speed and energy (Orin Nano, FPP *k_d* = 2) | **47.2 FPS, 21.17 ms, 7.47 W, 0.158 J per frame** |
| Uplink of one node (replay, mean of 2 runs) | 9,359 kB/h, against 33,192 kB/h for H.264 video |
| Median verified alert after the window ends | 1.75 s (gateway verification 273 ms) |

Test part: 86 videos with 76 falls from the Coffee room and Home scenes. All learned results are the mean of seeds 0, 1, and 2.

---

## 1. Accuracy on Le2i

![Le2i accuracy](docs/le2i_accuracy.png)

**(a)** Frame-level AUROC of every seed for each part of the scorer. **(b)** Video-level accuracy, recall, and specificity of the full scorer as the conformal level α of the decision threshold varies; α = 0.1 is used throughout.

| Scorer | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| CM-SSM (consistency) | 96.92 | 96.99 | 97.41 | 97.11 ± 0.26 |
| k-NN on features | 90.23 | 90.23 | 90.23 | 90.23 |
| k-NN on latent states | 91.63 | 93.80 | 93.20 | 92.88 ± 1.12 |
| CM-SSM + k-NN features | 96.86 | 96.88 | 97.30 | 97.01 ± 0.25 |
| CM-SSM + k-NN latent | 98.10 | 98.52 | 98.10 | 98.24 ± 0.24 |
| **Full (all three, Fisher's rule)** | **97.58** | **97.98** | **97.80** | **97.79 ± 0.20** |

The fusion rule was fixed before any test video was scored, so we report the full scorer even though CM-SSM + latent k-NN is slightly higher on Le2i.

| Video-level decision (full scorer) | Accuracy | Recall | Specificity |
|---|---|---|---|
| α = 0.05 | 94.19 | 96.05 | 80.00 |
| **α = 0.1** | **92.64** | **96.05** | **66.67** |
| Majority class (every video a fall) | 88.37 | 100 | 0 |

| Ablation | AUROC CM-SSM (%) | Node FPS |
|---|---|---|
| Pose on every frame (*k_d* = 1) | 97.16 | 29.4 |
| **FPP, *k_d* = 2** | **97.11** | **47.2** |
| FPP, *k_d* = 4 | 97.17 | — |
| Unseen rooms (Lecture room + Office, 60 videos, no retraining) | 89.03 (full: 90.16 ± 0.95) | — |

### Conformal thresholds (calibrated on 304 normal windows: 62 calibration + 242 K-fold out-of-fold)

| Seed | τ_lo (offload) | τ_hi (direct alert) | τ_g (gateway) | Normal windows offloaded | Normal windows alerted |
|---|---|---|---|---|---|
| 0 | 0.6246 | 0.8860 | 0.9704 | 11.0 % | 0.0 % |
| 1 | 0.6382 | 0.8574 | 0.9386 | 9.9 % | 0.0 % |
| 2 | 0.6321 | 0.8764 | 0.9692 | 8.8 % | 0.0 % |
| Target level | | | | α_off = 10 % | α_fa = 1 % |

The rates are measured on the 91 windows of the Le2i test videos without a fall.

---

## 2. Device–edge collaboration

![Network deployment](docs/network.png)

| Strategy (simulation, 3 seeds) | Event recall | False alarms / h | Offloaded | Uplink (kB/h) | Time to alert (s) |
|---|---|---|---|---|---|
| Node only | 81.6 % | 34.62 | 0 % | 27 | 1.37 |
| Always offload | 91.2 % | 46.15 | 100 % | 27,602 | 1.07 |
| Single threshold | 90.4 % | 20.77 | 38.1 % | 11,264 | 1.98 |
| **Two thresholds (ours)** | **90.4 %** | **20.77** | **33.5 %** | **9,741** | **1.74** |

False alarms per hour are computed over the 0.144 h of normal activity in the test part, so one alarm counts as 6.9 per hour.

![Fate of every fall](docs/le2i_fall_outcome.png)

Where each of the 76 test falls is decided, per seed: missed by the node, alerted directly, confirmed by the gateway, or rejected by the gateway.

### Real-time hardware-in-the-loop replay (Orin Nano node + AGX Orin gateway, bundle of seed 0)

| | Run 1 | Run 2 |
|---|---|---|
| Falls detected (of 76) | 65 | 60 |
| First alert from node / gateway | 7 / 58 | 4 / 56 |
| False alarms | 1 | 1 |
| Verified alert after window end, median | 1.76 s | 1.74 s |
| Gateway verification, median | 275 ms | 271 ms |
| Messages sent / lost | 208 / 0 | 209 / 0 |
| Uplink | 9,388 kB/h | 9,330 kB/h |

![Qualitative examples on Le2i](docs/qual_le2i.png)

---

## 3. Cost on the embedded devices

![Edge deployment](docs/edge.png)

| Node configuration (Orin Nano, TensorRT FP16, 640 px) | Pose + tracker | LK | CM-SSM + decision | Total | FPS | Power | Energy / frame |
|---|---|---|---|---|---|---|---|
| Pose on every frame (*k_d* = 1) | 25.33 ms | 3.59 ms | 4.68 ms | 33.98 ms | 29.4 | 7.70 W | 0.262 J |
| **FPP, *k_d* = 2** | **13.11 ms** | **3.34 ms** | **4.39 ms** | **21.17 ms** | **47.2** | **7.47 W** | **0.158 J** |

| Model | Parameters | GFLOPs |
|---|---|---|
| YOLO26n-pose, 640 px | 2.93 M | 7.6 per inference (≈ 3.8 per frame with *k_d* = 2) |
| CM-SSM | 36,930 | 0.00013 per frame |
| Gateway verifier (bidirectional CM-SSM) | — | 255.7 ms per window on the AGX Orin CPU |

![Node cost and uplink](docs/node_cost_uplink.png)

### Scorer cost against other skeleton-based methods

Each method runs with its official code and test settings on the Orin Nano GPU (15-W mode, PyTorch), one person, one window per frame. The pose front-end is the same for all methods and is not included.

![Scorer cost](docs/scorer_cost.png)

| Scorer | Parameters | MFLOPs / frame | ms / frame | Power (W) | Energy above idle (mJ / frame) |
|---|---|---|---|---|---|
| STG-NF | 616 | 0.63 | 23.89 | 6.06 | 18.7 |
| TrajREC (tiny) | 4.94 M | 179 | 19.22 | 6.30 | 20.3 |
| BiPOCO | 1.58 M | 45 | 33.27 | 6.18 | 31.2 |
| FG-Diff | 3.79 M | 9,860 | 831.8 | 6.63 | 1,153 |
| MoCoDAD | 142 k | 9,659 | 10,338 | 6.11 | 9,020 |
| **CM-SSM (ours)** | **36,930** | **0.13** | **4.71** | **5.95** | **3.3** |

In the deployed node, CM-SSM runs on the CPU (2.15 ms, 1.3 mJ per frame), because the GPU is busy with the pose network.

---

## Repository layout

```
checkpoints/cmssm_le2i/     CM-SSM weights: seed{0,1,2}.pt and the K-fold models seed{s}_cf5f{0..4}.pt
deploy/le2i_n640kd2/        deployment bundle (node.pt, gateway.pt, calib.npz, cfg.json) used in the Jetson replay
results/                    result files behind every number above (exact arguments stored under "args")
results/jetson_bench/       raw scorer measurements from the Orin Nano (one JSON per method and device)
splits/le2i.json            train / calibration / test split
logs/                       original terminal logs (per-seed numbers)
poe/                        library: features, CM-SSM, calibration, conformal decision, runtime
step01 … step14_*.py        pipeline: data, streams, training, evaluation, collaboration, devices
tools/                      evaluation (eval_hybrid.py), deployment export, benchmarks, verify_le2i.py
docs/                       figures of this README
SHA256SUMS.txt              checksums of all released checkpoints and result files
```

## Verify the reported numbers

```bash
pip install -r requirements.txt
python tools/verify_le2i.py
```

The script prints the AUROC and video accuracy of every scorer, the collaboration results, the thresholds of the deployment bundle, the Jetson scorer measurements, and checks the files against `SHA256SUMS.txt`.

## Reproduce

1. Download the Le2i fall dataset from its authors (it is not redistributed here) and set its path in `step01_prepare_data.py`.
2. Prepare the splits and extract the pose and motion streams with YOLO26n-pose at 640 px and FPP *k_d* = 2 (`step01_prepare_data.py`, `step02_extract_streams.py`).
3. Train CM-SSM with the reliability-weighted NLL loss for seeds 0, 1, 2 (`step03_train_mappers.py`).
4. Evaluate the scorers (`tools/eval_hybrid.py`) and the collaboration (`step07_collaboration.py`). The exact arguments of the released results are stored in each JSON file under `"args"`.
5. Export the deployment bundle (`tools/export_deploy.py`), then run `step12_node_runtime.py` on the Orin Nano and `step13_gateway_runtime.py` on the AGX Orin.
6. Scorer benchmark on the Orin Nano: clone the official repositories of the compared methods into `~/vad_baselines/`, then run `CK=deploy/le2i_n640kd2/node.pt bash run_bench_vad.sh`.

Measured with L4T R35.3.1 and TensorRT 8.5.2 on the Jetson Orin Nano 8 GB, and L4T R36.4.7 on the Jetson AGX Orin.

## Third-party components

- YOLO26n-pose from [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0); the weights are downloaded automatically and not included.
- Compared scorers, used only for measurement: [STG-NF](https://github.com/orhir/STG-NF), [MoCoDAD](https://github.com/aleflabo/MoCoDAD), [TrajREC](https://github.com/alexandrosstergiou/TrajREC), [BiPOCO](https://github.com/akanuasiegbu/BiPOCO), [FG-Diff](https://github.com/Xiaofeng-Tan/FG-Diff).
- Le2i fall dataset: please follow the license of its authors.

## Citation

The paper is under review at the *IEEE Internet of Things Journal*. A citation will be added here after publication.
