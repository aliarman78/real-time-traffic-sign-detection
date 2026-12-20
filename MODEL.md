# Running the R8 detector

This repository includes the inference code and label map. To run the detector, supply the original R8 checkpoint at `weights/best.pt` and your own image. The script checks the checkpoint digest before loading. Use trusted weights only.

In a fresh Python 3.12 environment, run the following from the repository root, replacing `road.jpg` with your image path.

```sh
python -m pip install -r requirements.txt
python detect.py road.jpg --out runs/road
```

Choose a new output directory for each run. Each image produces an annotated JPEG and a JSON list of class IDs, sign codes, confidence scores and corner coordinates in original image pixels. The defaults are CPU, 1024 px input, confidence 0.25. Use `--device 0` with a compatible CUDA installation. This runs the detector alone.

## Checkpoint provenance

- Run `R8_yolov8s_1024_blur`, YOLOv8s, seed 0, 33 TT100K classes in [training order](weights/classes.json).
- Internal timestamp 2026-10-22 12:05 UTC. Validation metrics match epoch 84 of the Step 15 log, with validation mAP@0.5 of 0.92368. The [test result](results/step15/results_R8.csv) was 0.93037.
- Required file `weights/best.pt`, 22,633,770 bytes. SHA-256 `aa729b3c870a654d0b25107908441e593ac728c10543c8bff0f9a4afa2b6707d`.
- Tested with Python 3.12, PyTorch 2.8.0 CPU, torchvision 0.23.0 and Ultralytics 8.4.183. The comparison pairs boxes of the same class by nearest corner coordinates. It fails on missing or extra boxes or differences above 3 px. This tolerance is a local regression check.
- Across the five selected scenes, all 29 saved predictions matched by class with no extra boxes. Maximum absolute coordinate difference was 1.141 px. This comparison measures agreement with earlier predictions. It does not establish benchmark accuracy or equivalence with TensorRT exports.

## Optional prediction comparison

If you have the original Step 26b images, put the unannotated files `4918.jpg`, `15332.jpg`, `36342.jpg`, `48010.jpg` and `50739.jpg` in `samples/`. Run `python detect.py samples` and then `python compare.py runs/r8`. The [saved coordinates](results/step26/predictions.csv) refer to the original full-resolution files.
