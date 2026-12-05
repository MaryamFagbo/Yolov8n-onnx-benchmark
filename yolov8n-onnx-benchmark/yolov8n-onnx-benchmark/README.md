# YOLOv8n → ONNX Export & Inference Benchmark

**Author:** Maryam Fagbo

A complete **train → export → benchmark** pipeline using the smallest YOLOv8 variant (`YOLOv8n`).

This project demonstrates the practical skills required to take an object detection model from training to a deployable format and measure its real-world inference performance.

---

## Problem Statement

Training a model is only half the work. In production, models must be exported to optimized formats (ONNX, TensorRT, etc.) and their latency/FPS carefully measured. Many candidates stop at training. This repository focuses on the full pipeline that companies actually care about.

---

## Objectives

- Fine-tune YOLOv8n on a public dataset
- Export the trained model to ONNX format
- Benchmark inference speed (PyTorch vs ONNX)
- Produce clean, reproducible results with proper methodology (warmup + percentiles)

---

## Features

- End-to-end training with Ultralytics
- ONNX export with graph simplification
- Latency & FPS benchmarking (GPU + CPU)
- Warm-up runs + mean / std / 95th percentile reporting
- Visual comparison chart

---

## Technologies Used

| Tool                    | Purpose                          |
|-------------------------|----------------------------------|
| Ultralytics YOLOv8      | Training & high-level inference  |
| PyTorch                 | Native model runtime             |
| ONNX + ONNX Runtime     | Model export & cross-platform inference |
| Google Colab (T4 GPU)   | Free training & benchmarking     |
| Matplotlib              | Results visualization            |

**Cost:** Fully free (Colab free tier + open-source libraries)

---

## Dataset

- **COCO128** (official Ultralytics subset of COCO)
- 128 images – deliberately small so the full pipeline can be completed in one session
- Used to demonstrate the complete workflow rather than maximize accuracy

---

## Results (Google Colab free T4 GPU)

| Backend                  | Device | Mean Latency | FPS   | Notes                              |
|--------------------------|--------|--------------|-------|------------------------------------|
| **PyTorch**              | GPU    | 16.6 ms      | **60.2** | Fastest configuration              |
| ONNX (Ultralytics API)   | GPU    | 130.0 ms     | 7.7   | High-level wrapper overhead        |
| PyTorch                  | CPU    | 91.4 ms      | 10.9  | CPU baseline                       |
| Pure ONNX Runtime        | CPU*   | ~103 ms      | ~9.7  | CUDA provider unavailable on Colab |

\* On the free Colab runtime, `onnxruntime-gpu` fell back to the CPU execution provider due to environment constraints. This is a known limitation of the free tier.

![Benchmark Chart](benchmark_fps.png)

---

## Project Structure

```text
yolov8n-onnx-benchmark/
├── README.md
├── requirements.txt
├── .gitignore
├── benchmark_fps.png
├── scripts/
│   └── benchmark.py
└── weights/
    ├── best.pt          # Trained PyTorch weights (add after training)
    └── best.onnx        # Exported ONNX model (add after export)
```

---

## How to Reproduce

### 1. Environment
```bash
pip install -r requirements.txt
```

### 2. Training (example)
```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='coco128.yaml', epochs=20, imgsz=640, batch=16)
```

### 3. Export to ONNX
```python
model = YOLO('runs/detect/yolov8n_coco128/weights/best.pt')
model.export(format='onnx', imgsz=640, simplify=True)
```

### 4. Benchmark
```bash
python scripts/benchmark.py
```

Methodology includes:
- 10–15 warm-up runs
- 50 timed runs
- Mean, standard deviation, and 95th percentile latency
- FPS = 1000 / mean_latency_ms

---

## Key Learnings

- Difference between training-time and inference-time performance
- Importance of proper benchmarking methodology (warmup, percentiles)
- ONNX as a portable intermediate representation
- Real-world friction: high-level APIs vs pure runtime performance
- Free-tier environment limitations (CUDA provider availability)

---

## Limitations

- Small dataset (COCO128) → not intended for high accuracy claims
- ONNX Runtime CUDA provider was unavailable on the free Colab instance used
- No TensorRT optimization (would require additional setup)

---

## Future Improvements

- Re-run pure ONNX Runtime benchmark on a local machine with proper CUDA setup
- Add TensorRT export and comparison
- Test INT8 quantization
- Expand to a more domain-specific dataset (e.g. hard-hat / safety detection)

---

## Learning Outcomes

- Transfer learning with YOLO
- Model export to ONNX
- Inference benchmarking methodology
- Understanding of deployment pipeline stages
- Practical experience with free GPU environments

---

## Author

**Maryam Fagbo**

---

## License

This project is released under the MIT License.  
YOLOv8 is licensed under AGPL-3.0 by Ultralytics.
