# Real-time traffic sign detection with YOLOv8

**Ali Arman · Master's thesis · Chang'an University**

In a comparison of 11 detector configurations, YOLOv8s at 1024 px detected more small traffic signs than the 640 px baseline. Across three training seeds, small-sign mAP@0.5 rose from **0.715 to 0.844** with the final training recipe.

Higher resolution alone came with a trade-off. On images with 15 pixels of horizontal motion blur, the 1024 px detector scored below the baseline. Adding motion blur during training raised its score from **0.530 to 0.839**.

![Clean and blurred mAP for three YOLOv8s configurations](figures/motion-blur.png)

[Check the results](#checking-the-results) · [Colab notebook guide](NOTEBOOKS.md) · [Inference requirements](MODEL.md)

## Resolution and motion blur

| YOLOv8s configuration | Clean test mAP@0.5 | 15 px horizontal blur mAP@0.5 |
| --- | ---: | ---: |
| R1 · 640 px | 0.834 | 0.608 |
| R4 · 1024 px | 0.928 | 0.530 |
| R8 · 1024 px with blur augmentation | 0.930 | 0.839 |

These are seed 0 results. See the [resolution comparison](results/step12/results_upgrade.csv), [R8 evaluation](results/step15/results_R8.csv), [original blur tests](results/step14/robustness_step14.csv) and [R8 blur tests](results/step15/robustness_step15.csv). The clean-image change from R4 to R8 was small, with a [paired bootstrap 95% interval](results/step16/bootstrap_paired_differences.csv) of −0.003 to +0.007.

## How stable was the improvement?

The study compared 11 detector configurations. Only the baseline (R1) and final model (R8) were trained with three seeds. The entries below show the mean and sample standard deviation across seeds 0, 1 and 2.

| TT100K mAP@0.5 | R1 | R8 |
| --- | ---: | ---: |
| Overall | 0.838 ± 0.004 | 0.926 ± 0.004 |
| Small signs | 0.715 ± 0.010 | 0.844 ± 0.008 |
| 15 px horizontal blur | 0.604 ± 0.006 | 0.836 ± 0.003 |

[Seed summary](results/step19/seed_summary.csv) · [Individual runs](results/step19/results_step19.csv) · [Test curves and confusion matrices](figures/)

## Other benchmarks

- On the [45-class TT100K split](results/step17/results_std45.csv), mAP@0.5 rose from 0.792 to 0.901. AP@0.5 increased for all 45 classes.
- On [CCTSDB 2021 without retraining](results/step20/cctsdb_results.csv), R1 scored 0.401, R4 scored 0.529 and R8 scored 0.515. With [training on CCTSDB](results/step22/cctsdb_trained_official.csv), the baseline and final recipes scored 0.815 and 0.860 under the official validator. Step 22's bootstrap uses a separate evaluation pipeline.
- In a [separate timing comparison](results/step23/results_step23.csv), R4 at 1024 px and YOLOv8m at 640 px both ran at about 48 FPS. R4 gained [0.048 mAP@0.5](results/step23/bootstrap_paired_differences.csv). Timing varies across sessions.

## Deployment

[TensorRT benchmarks](results/step18/tensorrt_int8.csv) for the final detector on a Tesla T4, batch size 1, excluding the optional speed-limit classifier.

| Precision | Latency per image | FPS | mAP@0.5 |
| --- | ---: | ---: | ---: |
| FP16 | 15.97 ms | 62.6 | 0.928 |
| INT8 | 11.89 ms | 84.1 | 0.922 |

## Checking the results

The two checks below need Python 3.10 or later and the files in this repository. They run without a GPU, model weights or downloaded datasets.

```sh
python check_results.py
python check_dataset.py
```

The first script checks selected CSV values, recomputes seed statistics and matches saved predictions to labels on five example scenes. The second checks the class order, split counts and filename overlap. To regenerate the chart, install Matplotlib and run `python plot_results.py`.

### Data and reproducibility

The [split manifest](configs/splits.csv) lists 5,493 training, 610 validation and 3,067 test images. The historical filename [TT100K_45class.yaml](configs/TT100K_45class.yaml) contains the 33 labels used in the main study. The separate 45-class experiment uses Step 17.

The [17 notebooks](NOTEBOOKS.md) document the experiments. Training requires external datasets and preparation steps. Inference requires the original [R8 checkpoint](MODEL.md). The repository excludes weights, dataset photographs and model exports. The reported speed and accuracy come from saved experiments. Running the two checks does not repeat training or inference.

Steps 10 and 24 cover earlier YOLOv8n and YOLOv8s checkpoints. The background-heavy TT100K “other” split served as an evaluation check. The main comparisons above use the official test split. The original Drive inventory lists `Thesis_Training_Notebook` and `Step10_TestSplit`. Neither notebook is included here.
