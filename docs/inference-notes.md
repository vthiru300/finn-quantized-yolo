# LPYOLO FPGA Inference Notes

This document describes the prerequisites, architecture of the deployment pipeline, and step-by-step execution workflow for running **image** and **video** face-detection inference on a PYNQ FPGA board using the existing pretrained LPYOLO bitstream and FINN driver in this repository.

> **Scope Note:** These notes cover **inference execution and evaluation** using the pretrained artifacts in `src/deploy/bitfile/`. Model training (Brevitas QAT), ONNX export, and FINN hardware bitstream generation are outside the scope of this fork; refer to the upstream [LPYOLO repository](https://github.com/sefaburakokcu/finn-quantized-yolo) and deployment guide linked in [`../README.md`](../README.md) for those stages.

---

## 1. Relevant Deployment Files

```text
finn-quantized-yolo/
├── inputs/
│   ├── images/sample.jpg             # Input images (.jpg) for inference.ipynb
│   └── videos/sample.mp4             # Input video (.mp4) for video_demo.ipynb
├── src/
│   └── deploy/
│       ├── bitfile/
│       │   ├── finn-accel.bit        # FINN-generated FPGA bitstream
│       │   ├── finn-accel.hwh        # Hardware handoff metadata for PYNQ
│       │   └── scale.npy             # Output dequantization / scaling factor
│       ├── driver/
│       │   ├── driver.py             # I/O shape & datatype specification (io_shape_dict)
│       │   ├── driver_base.py        # FINNExampleOverlay (PYNQ Overlay wrapper)
│       │   └── finn/                 # FINN runtime helper utilities
│       ├── inference.ipynb           # Still-image face detection notebook
│       ├── video_demo.ipynb          # Video-stream face detection notebook
│       ├── save_inference_results.py # CLI script for saving WIDER FACE-style txt predictions
│       ├── models.py                 # PyTorch Detect head (grid + anchor decoding)
│       └── utils.py                  # letterbox, scale_coords, NMS, visualize_boxes
└── video_demo_comp.mp4               # Recorded video inference demo
```

---

## 2. Prerequisites

### Hardware
- A **PYNQ-Z2** (or compatible Zynq-7000) FPGA board booted with a PYNQ Linux image and Jupyter Notebook server accessible over Ethernet/USB.

### Software & Runtime Dependencies
Per [`../README.md`](../README.md) and the deployment notebooks:
- **FINN:** `0.7` (runtime driver files are included under `src/deploy/driver/`).
- **PyTorch & Torchvision:** `torch >= 1.8.1` (for PYNQ-Z2 ARMv7 with Python 3.8: `torch-1.8.1-cp38-cp38-linux_armv7l.whl` and `torchvision-0.9.1-cp38-cp38-linux_armv7l.whl`).
- **Bitpacking libraries:** `bitstring` (and its dependency `bitarray`, installed in Cell 0 of `inference.ipynb` via `!pip install bitstring`) and `bitstream` (`pip install bitstream` per upstream `README.md`).
- **Python libraries:** `opencv-python` (`cv2`), `numpy`, `matplotlib`, `ipython` (`IPython.display`), and `pynq`.

### Deployment Artifacts
Ensure the following files from the selected pretrained `*_deploy.zip` archive are present in `src/deploy/bitfile/` (already included in this repository):
- `finn-accel.bit`
- `finn-accel.hwh`
- `scale.npy`

---

## 3. Inference Pipeline & Tensor Flow

Both notebooks share the same hardware/software split: the quantized backbone executes on the FPGA programmable logic via `FINNExampleOverlay`, while preprocessing and YOLO detection-head decoding run on the ARM processor.

### Accelerator I/O Specification (`src/deploy/driver/driver.py`)
- **Platform:** `zynq-iodma` (`idma0` input DMA, `odma0` output DMA)
- **Batch size:** `1`
- **Input tensor:** `UINT8`, NHWC shape `(1, 416, 416, 3)`
- **Output tensor:** `INT8`, NHWC shape `(1, 13, 13, 18)`
- **External weights:** `0` (weights reside in on-chip FPGA memory)

### Host-Side Processing Steps
1. **Preprocessing (`utils.py`):**
   - `letterbox(img, (416, 416), auto=False)` resizes and pads the input image to `416x416` while preserving aspect ratio.
   - Convert channel order from OpenCV BGR to RGB (`img[:, :, ::-1]`), cast to `np.uint8`, and expand batch dimension (`np.expand_dims(img, 0)`).
2. **FPGA Execution (`driver_base.py`):**
   - `driver.execute(driver_in)` packs the input into the PYNQ DMA buffer, runs the FINN accelerator overlay, and returns the raw `INT8` output tensor.
3. **Scaling & Detection Head (`models.py`):**
   - Multiply raw output by `scale = np.load("./bitfile/scale.npy")`.
   - Transpose from NHWC `(1, 13, 13, 18)` to NCHW `(1, 18, 13, 13)` and convert to a PyTorch tensor.
   - Pass through `Detect(nc=1, anchors)` with `stride = [32]` and `anchors = np.array([[10, 14, 23, 27, 37, 58]]) / np.array([32])` to decode bounding-box centers/dimensions and confidence scores.
4. **Post-Processing & Coordinate Mapping (`utils.py`):**
   - Apply `non_max_suppression` to filter overlapping detections.
   - Call `scale_coords(img.shape, det[:, :4], img_org.shape).round()` to map coordinates from the `416x416` letterboxed frame back to the original image/frame resolution.

---

## 4. Execution Steps on the PYNQ Board

### Step 1: Prepare the Repository on PYNQ
1. Connect to the PYNQ board (via SSH or Jupyter terminal) and navigate to the Jupyter notebooks directory (e.g., `/home/xilinx/jupyter_notebooks/`).
2. Clone or copy this repository into that directory and install the ARMv7 PyTorch/Torchvision wheels and `bitstream` / `bitstring` packages if not already installed in the `pynq-venv` environment.
3. Open Jupyter Notebook in your browser and navigate to `finn-quantized-yolo/src/deploy/`.
   > **Important:** Run all notebooks and scripts with `src/deploy/` as the working directory so relative paths (`./bitfile/finn-accel.bit`, `./bitfile/scale.npy`, `../../inputs/...`) resolve correctly.

### Step 2: Run Still-Image Inference (`src/deploy/inference.ipynb`)
1. Place `.jpg` test images inside `inputs/images/`.
2. Open `src/deploy/inference.ipynb` in Jupyter Notebook.
3. Execute the cells sequentially:
   - **Cell 0:** Installs `bitstring` if needed.
   - **Cell 1:** Imports OpenCV, NumPy, PyTorch, Matplotlib, `FINNExampleOverlay`, `Detect`, and helper utilities.
   - **Cell 2:** Programs the FPGA bitstream (`./bitfile/finn-accel.bit`) via `FINNExampleOverlay`.
   - **Cell 3:** Globs `../../inputs/images/*.jpg` and creates `../../test_outputs/`.
   - **Cell 4:** Initializes `names = ['face']`, `nc = 1`, normalized `anchors`, `scale`, and `detect_head`.
   - **Cell 5:** Iterates over each image, executes FPGA inference, applies `non_max_suppression(pred, conf_thres=0.20, iou_thres=0.10, max_det=1000)`, prints the detected face count, draws labeled bounding boxes with `visualize_boxes`, saves outputs to `../../test_outputs/<index>.jpg`, and displays each image inline.

### Step 3: Run Video Inference (`src/deploy/video_demo.ipynb`)
1. Place target `.mp4` video files inside `inputs/videos/` (e.g., `inputs/videos/sample.mp4`).
2. Open `src/deploy/video_demo.ipynb` in Jupyter Notebook.
3. Execute the setup cells sequentially:
   - **Cell 1:** Imports `cv2`, `torch`, `numpy`, `IPython.display`, `FINNExampleOverlay`, `Detect`, and utilities.
   - **Cell 2:** Defines `inference(img_org, driver)` with `non_max_suppression(pred, conf_thres=0.10, iou_thres=0.10, max_det=20)` and draws green rectangles `(0, 255, 0)` around detected faces.
   - **Cell 3:** Loads `./bitfile/finn-accel.bit` onto the FPGA via `FINNExampleOverlay`.
   - **Cell 4:** Sets `names`, `nc`, `anchors`, `scale`, `detect_head`, and `process_rate = 5` (samples every 5th video frame).
4. Execute the video playback cell (e.g., Cell 5 for `../../inputs/videos/sample.mp4`). Annotated JPEG frames stream directly into the Jupyter cell output via `display_handle.update(...)`. Interrupt the kernel (`KeyboardInterrupt`) when finished so `video.release()` runs cleanly in the `finally` block.

### Optional: Batch Text-File Output (`src/deploy/save_inference_results.py`)
For generating `.txt` detection files from a folder of images via the CLI, run from `src/deploy/`:
```bash
python save_inference_results.py \
  --source ../../inputs/images/ \
  --bitfile ./bitfile/finn-accel.bit \
  --outputs ./outputs/
```

**Implementation Notes (`save_inference_results.py`):**
- **Input format:** `load_images()` searches for `.jpg` files (`glob.glob(source + "**/*.jpg")`).
- **Scale file loading:** Although `--scaleparams` is accepted by the argument parser, it is currently not used by the implementation; `infer_and_save_results()` directly calls `np.load("scale.npy")` from the current working directory (so `scale.npy` must be present in the working directory when running the script).
- **Input size (`--img_size`):** `--img_size` is not a configurable CLI option in practice because its `argparse` definition lacks type conversion from a CLI string to a tuple and relies on the default `(416, 416)` value.
- **Bitfile path:** Pass `--bitfile ./bitfile/finn-accel.bit` when running from `src/deploy/`, since the script's default is `../bitfile/finn-accel.bit`.
