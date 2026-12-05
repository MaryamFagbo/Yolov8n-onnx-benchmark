"""
YOLOv8n Inference Benchmark
Author: Maryam Fagbo

Compares PyTorch vs ONNX Runtime inference speed.
Includes proper warm-up and percentile statistics.
"""

import time
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------------------------------
# Configuration
# -------------------------------------------------
PT_PATH   = 'weights/best.pt'
ONNX_PATH = 'weights/best.onnx'
IMAGE     = 'https://ultralytics.com/images/bus.jpg'
WARMUP    = 10
RUNS      = 50
IMGSZ     = 640

def benchmark(model, name, device, warmup=WARMUP, runs=RUNS):
    """Return latency statistics in milliseconds."""
    print(f"\nBenchmarking {name} on {device}...")

    # Warm-up
    for _ in range(warmup):
        model.predict(IMAGE, imgsz=IMGSZ, verbose=False, device=device)

    # Timed runs
    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(IMAGE, imgsz=IMGSZ, verbose=False, device=device)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # ms

    latencies = np.array(latencies)
    mean = latencies.mean()
    std  = latencies.std()
    p95  = np.percentile(latencies, 95)
    fps  = 1000 / mean

    print(f"  Mean latency : {mean:.2f} ms ± {std:.2f}")
    print(f"  95th perc.   : {p95:.2f} ms")
    print(f"  FPS          : {fps:.1f}")

    return {
        "name": name,
        "device": str(device),
        "mean_ms": mean,
        "std_ms": std,
        "p95_ms": p95,
        "fps": fps
    }


def main():
    # Check weights exist
    if not Path(PT_PATH).exists():
        print(f"Error: {PT_PATH} not found. Please place your trained weights in the weights/ folder.")
        return
    if not Path(ONNX_PATH).exists():
        print(f"Error: {ONNX_PATH} not found. Please export the model to ONNX first.")
        return

    pt_model   = YOLO(PT_PATH)
    onnx_model = YOLO(ONNX_PATH)

    results = []

    # 1. PyTorch on GPU
    results.append(benchmark(pt_model, "PyTorch", device=0))

    # 2. ONNX on GPU
    results.append(benchmark(onnx_model, "ONNX Runtime", device=0))

    # 3. PyTorch on CPU
    results.append(benchmark(pt_model, "PyTorch", device="cpu"))

    # Summary table
    print("\n" + "="*65)
    print(f"{'Backend':<18} {'Device':<8} {'Mean (ms)':<12} {'FPS':<8} {'P95 (ms)'}")
    print("-"*65)
    for r in results:
        print(f"{r['name']:<18} {r['device']:<8} {r['mean_ms']:<12.2f} {r['fps']:<8.1f} {r['p95_ms']:.2f}")
    print("="*65)

    # Bar chart
    names = [f"{r['name']}\n({r['device']})" for r in results]
    fps_values = [r['fps'] for r in results]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, fps_values, color=['#1f77b4', '#2ca02c', '#ff7f0e'])
    plt.ylabel("Frames Per Second (FPS)")
    plt.title("YOLOv8n Inference Speed – PyTorch vs ONNX\nAuthor: Maryam Fagbo")
    plt.grid(axis='y', alpha=0.3)

    for bar, val in zip(bars, fps_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{val:.1f}", ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig('benchmark_fps.png', dpi=150)
    print("\nChart saved as: benchmark_fps.png")


if __name__ == "__main__":
    main()
