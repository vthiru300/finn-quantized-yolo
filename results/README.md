# Inference Results & Artifacts

This directory is designated for organizing saved outputs, screenshots, and verified hardware benchmark measurements from running LPYOLO inference on the PYNQ FPGA board.

## Existing Artifacts in This Repository
At present, qualitative inference results from the PYNQ board runs are stored in:
- [`../src/deploy/inference.ipynb`](../src/deploy/inference.ipynb) — Contains saved notebook cell outputs (detected face counts and embedded PNG visualizations with bounding boxes) from running image inference on the PYNQ board.
- [`../src/deploy/video_demo.ipynb`](../src/deploy/video_demo.ipynb) — Contains an embedded JPEG frame output from running video inference on the PYNQ board.
- [`../video_demo_comp.mp4`](../video_demo_comp.mp4) — Recorded compressed video demonstration showing face-detection bounding boxes.

> **Note:** No fabricated or estimated performance metrics (FPS, latency, accuracy, or FPGA resource utilization) are included in this repository. Only measurements directly observed from board execution or Vivado/FINN build reports should be recorded here.

---

## Recommended Structure for Future Additions

When adding exported screenshots, annotated videos, or hardware benchmark logs from future runs, organize them under `results/` as follows:

```text
results/
├── README.md
├── images/        # Exported annotated output images & Jupyter screenshots (.png / .jpg)
├── videos/        # Recorded or exported annotated inference video clips (.mp4)
└── benchmarks/    # Measured throughput, latency, or resource logs (e.g., nw_metrics.txt)
```

### What to Document Alongside New Results
- **Screenshots / Images (`results/images/`):** Note the input image source, confidence/IoU thresholds used (e.g., `conf_thres=0.20`, `iou_thres=0.10`), and observed bounding-box behavior.
- **Videos (`results/videos/`):** Note the input video resolution, `process_rate` frame-sampling setting, and threshold values.
- **Benchmarks (`results/benchmarks/`):** Record exact hardware board model, FPGA clock frequency (`fclk_mhz`), batch size, whether timing covers FPGA-only (`driver.py --exec_mode throughput_test` -> `nw_metrics.txt`) or full end-to-end host + FPGA pipeline, and raw tool outputs without rounding or extrapolation.
