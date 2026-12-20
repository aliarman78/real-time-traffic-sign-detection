# Real-time traffic sign detection

Ali Arman · Master's thesis, Chang'an University

This working copy contains 17 Google Colab notebooks. The original step numbers match the experiment folders. Outputs, session metadata and chat instructions have been removed. The training and evaluation logic is unchanged.

## Before running

Use a fresh Colab GPU runtime with an isolated Google Drive project folder at `MyDrive/TrafficSignThesis`. Check paths before running. The notebooks write checkpoints and results to Drive, reuse cached runs and delete temporary datasets. Use a separate copy of the data. Most notebooks install Ultralytics 8.4.183.

## R8 dataset setup

1. Copy [TT100K_45class.yaml](configs/TT100K_45class.yaml) to `MyDrive/TrafficSignThesis/01_dataset/` under its original name. The historical filename refers to 45 classes, but the file maps IDs 0–32. Step 15 reads the names in line order and writes its own runtime configurations. Its training root is `/content/TT33_1024` and its test root is `/content/TT33_test`. Use Step 17 for the separate 45-class benchmark.
2. Keep `TT100K_33class_trainval_1024.tar` and `TT100K_33class_test.tar` in that same Drive folder. Step 12 can rebuild the training archive. The earlier Drive inventory calls the test-split notebook `Step10_TestSplit`. Its code was unavailable, so the exact test archive creation procedure remains unverified. The archives are outside this bundle.
3. Run `python check_dataset.py` from the project root to compare [split records](configs/splits.csv) with Step 12 statistics. Pass `--archives "/path/to/01_dataset"` to additionally compare JPG filenames in both archives without extracting them. This does not verify pixels or box coordinates.

The manifest combines Step 12 train/validation assignments (split seed 96) with Step 18 test counts. The training, validation and test sets contain 5,493, 610 and 3,067 images respectively. The split seed is independent of the training seeds.

The R8 inference weights are excluded. Colab expects R8 at `02_models/upgrade_runs/R8_yolov8s_1024_blur/weights/best.pt` under the Drive project folder. Step 24 needs the original July checkpoints. The CCTSDB experiments require separate data.

## Experiment map

Start with Step 12 for the baseline and resolution comparison. Continue with Steps 14 and 15 for degradation tests and blur training. Use the R8 model from Step 15 for the final detector. Step 12 describes the earlier P2 candidate.

| Steps | Purpose |
| --- | --- |
| 16, 17 | Bootstrap intervals and separate 45-class benchmark |
| 18, 19 | Tiling, TensorRT, additional seeds for R1 and R8, RT-DETR |
| 20, 20b | Weather evaluation and bootstrap of saved predictions |
| 21, 21b | Speed-limit classification using Step 18 predictions and timing |
| 22 | CCTSDB training |
| 23–25 | Compute comparison, background check and YOLOv8n-P2 |
| 26, 26b | Figure 5.3 examples and inputs |

## Selected TT100K results

These values come from the original saved outputs. The experiments have not been rerun for this package.

| Comparison | mAP@0.5 | Step |
| --- | --- | --- |
| YOLOv8s at 640 vs 1024 px, seed 0 | 0.8342 → 0.9280 | 12 |
| 1024 px under 15 px horizontal motion blur, without vs with blur training, seed 0 | 0.5299 → 0.8389 | 14, 15 |
| Baseline, mean ± sample SD over three seeds | 0.8379 ± 0.0041 | 19 |
| Final model, mean ± sample SD over three seeds | 0.9264 ± 0.0043 | 19 |
| Final model, TensorRT INT8, Tesla T4, batch 1, 84.1 FPS | 0.9223 | 18 |

## Notebooks

- [Step12_Upgrade_Training.ipynb](notebooks/Step12_Upgrade_Training.ipynb)
- [Step14_Robustness_Speed.ipynb](notebooks/Step14_Robustness_Speed.ipynb)
- [Step15_Blur_Robust_Training.ipynb](notebooks/Step15_Blur_Robust_Training.ipynb)
- [Step16_Bootstrap_CI.ipynb](notebooks/Step16_Bootstrap_CI.ipynb)
- [Step17_Standard45_Classes.ipynb](notebooks/Step17_Standard45_Classes.ipynb)
- [Step18_Tiling_INT8_Figures.ipynb](notebooks/Step18_Tiling_INT8_Figures.ipynb)
- [Step19_Seeds_RTDETR.ipynb](notebooks/Step19_Seeds_RTDETR.ipynb)
- [Step20_CCTSDB_RealWeather.ipynb](notebooks/Step20_CCTSDB_RealWeather.ipynb)
- [Step20b_CCTSDB_Bootstrap.ipynb](notebooks/Step20b_CCTSDB_Bootstrap.ipynb)
- [Step21_SpeedLimit_Classifier.ipynb](notebooks/Step21_SpeedLimit_Classifier.ipynb)
- [Step21b_SecondStage_Speed.ipynb](notebooks/Step21b_SecondStage_Speed.ipynb)
- [Step22_CCTSDB_Training.ipynb](notebooks/Step22_CCTSDB_Training.ipynb)
- [Step23_YOLOv8m_MatchedCompute.ipynb](notebooks/Step23_YOLOv8m_MatchedCompute.ipynb)
- [Step24_Background_Check.ipynb](notebooks/Step24_Background_Check.ipynb)
- [Step25_YOLOv8n_P2.ipynb](notebooks/Step25_YOLOv8n_P2.ipynb)
- [Step26_Figure5_3_Examples.ipynb](notebooks/Step26_Figure5_3_Examples.ipynb)
- [Step26b_Figure5_3_Inputs.ipynb](notebooks/Step26b_Figure5_3_Inputs.ipynb)
