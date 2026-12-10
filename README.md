# LPYOLO: Low Precision YOLO for Face Detection on FPGA

> **Fork Notice:** This is a personal fork of [`sefaburakokcu/finn-quantized-yolo`](https://github.com/sefaburakokcu/finn-quantized-yolo) documenting FPGA-based image and video face-detection inference execution and evaluation on a PYNQ board. All model architecture, quantization-aware training, ONNX export, and FINN accelerator synthesis belong to the original LPYOLO authors.

## Contents
- [My Contribution: FPGA-Based Face Detection Inference](#my-contribution-fpga-based-face-detection-inference)
- [Technology Stack](#technology-stack)
- [Inference Workflows](#inference-workflows)
- [Results](#results)
- [Additional Documentation](#additional-documentation)
- [Introduction](#introduction)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Citation](#citation)
- [Attribution and License](#attribution-and-license)

---

## My Contribution: FPGA-Based Face Detection Inference

My contribution in this fork focuses strictly on **deploying, executing, and evaluating inference** on the PYNQ FPGA platform using the existing pretrained LPYOLO model, pre-built FINN bitstream, and deployment scripts provided by the original authors.

Specifically, my work consisted of:
- **Image inference on PYNQ FPGA:** Configured the runtime environment on the PYNQ board and ran still-image face detection using [`src/deploy/inference.ipynb`](src/deploy/inference.ipynb).
- **Video inference on PYNQ FPGA:** Executed frame-sampled video face detection using [`src/deploy/video_demo.ipynb`](src/deploy/video_demo.ipynb) and recorded a compressed video demonstration in [`video_demo_comp.mp4`](video_demo_comp.mp4).
- **Qualitative output verification:** Executed the end-to-end FINN overlay workflow (`FINNExampleOverlay`) and observed bounding-box predictions and face detections across test images and video frames.

### Scope Clarification
- **Included in my work:** Hardware setup on the PYNQ board, installing runtime dependencies, running the FINN inference notebooks on images and videos, and verifying face-detection bounding boxes.
- **Not part of my work:** Designing the LPYOLO network architecture, implementing quantization-aware training (Brevitas), training on WIDER FACE, exporting ONNX models, or synthesizing the FINN FPGA bitstream/IP.

---

## Technology Stack

- **YOLO (You Only Look Once):** A single-stage object detection paradigm that predicts bounding-box coordinates, objectness, and class probabilities in a single forward pass over a spatial grid. In this deployment, [`src/deploy/models.py`](src/deploy/models.py) implements the `Detect` head (`nc = 1`, class `face`, `stride = [32]`), and [`src/deploy/utils.py`](src/deploy/utils.py) provides `letterbox` preprocessing, `scale_coords` rescaling, and `non_max_suppression`.
- **Quantized Neural Networks (QNNs):** Neural networks trained with reduced-precision weights and activations (e.g., `xWyA` low-bitwidth configurations via Xilinx Brevitas) rather than 32-bit floating point. Lower bitwidth reduces memory bandwidth and compute requirements, enabling efficient FPGA execution. In this deployment's driver ([`src/deploy/driver/driver.py`](src/deploy/driver/driver.py)), accelerator inputs are `UINT8` and raw accelerator outputs are `INT8`, rescaled on the host using `./bitfile/scale.npy`.
- **FINN:** An experimental framework from Xilinx Research Labs (AMD) that compiles Brevitas-trained quantized neural networks into streaming dataflow FPGA accelerators. It generates the FPGA bitstream (`finn-accel.bit`), hardware handoff file (`finn-accel.hwh`), and Python overlay driver (`FINNExampleOverlay` in [`src/deploy/driver/driver_base.py`](src/deploy/driver/driver_base.py)) using `zynq-iodma` DMA channels (`idma0` / `odma0`).
- **PYNQ:** An open-source Python framework for AMD/Xilinx Zynq SoCs (such as the PYNQ-Z2) that lets host Python code (OpenCV, PyTorch, NumPy, Matplotlib) load FPGA bitstreams, allocate contiguous memory buffers, and run hardware-accelerated inference interactively inside Jupyter Notebook.

---

## Inference Workflows

Both inference workflows execute the quantized LPYOLO backbone on the FPGA via `FINNExampleOverlay` and perform decoding, Non-Maximum Suppression (NMS), and visualization on the ARM host. Detailed prerequisites and step-by-step instructions are documented in [`docs/inference-notes.md`](docs/inference-notes.md).

### 1. Image Inference Workflow ([`src/deploy/inference.ipynb`](src/deploy/inference.ipynb))
1. **Overlay initialization:** Load `./bitfile/finn-accel.bit` onto the FPGA with `platform="zynq-iodma"`, `batch_size=1`, and `io_shape_dict` (`ishape_normal=(1, 416, 416, 3)`, `oshape_normal=(1, 13, 13, 18)`).
2. **Input loading & preprocessing:** Read `.jpg` files from `inputs/images/`, apply `letterbox` resizing/padding to `(416, 416)` (`auto=False`), convert BGR to RGB, cast to `np.uint8`, and add a batch dimension.
3. **FPGA execution:** Call `driver.execute(driver_in)` to transfer the image over DMA and retrieve the `(1, 13, 13, 18)` `INT8` feature map.
4. **Host post-processing:** Multiply output by `./bitfile/scale.npy`, transpose from NHWC to NCHW `(0, 3, 1, 2)`, decode boxes via `Detect(nc=1, anchors)`, and filter detections using `non_max_suppression(conf_thres=0.20, iou_thres=0.10, max_det=1000)`.
5. **Visualization:** Rescale coordinates to original image dimensions (`scale_coords`), draw bounding boxes and confidence labels (`visualize_boxes`), save annotated `.jpg` files to `test_outputs/`, and render inline in Jupyter.

### 2. Video Inference Workflow ([`src/deploy/video_demo.ipynb`](src/deploy/video_demo.ipynb))
1. **Overlay & parameter setup:** Initialize `FINNExampleOverlay`, `./bitfile/scale.npy`, and `Detect(nc=1, anchors)` with `process_rate = 5` (runs inference on every 5th frame).
2. **Frame capture:** Open a video source (e.g., `inputs/videos/sample.mp4`) with `cv2.VideoCapture`.
3. **Per-frame FPGA inference:** For each sampled frame, run the `inference(frame, driver)` helper (`letterbox` to `(416, 416)`, `driver.execute`, `scale`, `Detect`, and `non_max_suppression` with `conf_thres=0.10`, `iou_thres=0.10`, `max_det=20`).
4. **Live Jupyter display:** Rescale coordinates, draw green bounding boxes (`cv2.rectangle`), JPEG-encode the frame (`cv2.imencode('.jpeg', frame)`), and update the notebook output stream via `IPython.display`.

---

## Results

Inference was successfully executed on the PYNQ board for both still images and video streams using the pretrained LPYOLO deployment files:

- **Image Inference:** Verified in [`src/deploy/inference.ipynb`](src/deploy/inference.ipynb) across multiple test images, with saved execution outputs showing detected face counts and rendered bounding boxes around faces.
- **Video Inference:** Verified in [`src/deploy/video_demo.ipynb`](src/deploy/video_demo.ipynb) with real-time Jupyter frame updates displaying bounding boxes on video frames, alongside a recorded demonstration in [`video_demo_comp.mp4`](video_demo_comp.mp4).
- **Measurements & Artifacts:** Quantitative benchmarks (FPS, latency, mAP accuracy, and FPGA LUT/BRAM/DSP utilization) were not measured in this fork and are not reported. Instructions for organizing saved screenshots and future hardware benchmark logs are in [`results/README.md`](results/README.md).

---

## Additional Documentation

- [`docs/inference-notes.md`](docs/inference-notes.md) — Detailed inference workflow, tensor shapes, prerequisites, and step-by-step execution notes.
- [`results/README.md`](results/README.md) — Guide for storing output screenshots, video captures, and future benchmark measurements.

---

## Introduction

This repo contains evaluation and deploy scripts for official [LPYOLO: Low Precision YOLO for Face Detection on FPGA](https://arxiv.org/abs/2207.10482) paper.
Models are trained by [Brevitas](https://github.com/Xilinx/brevitas) which is a PyTorch research library for quantization-aware training (QAT) and exported to [ONNX]([https://onnx.ai). [FINN](https://github.com/Xilinx/finn) which is an experimental framework from Xilinx Research Labs to explore deep neural network inference on FPGAs is used for deploying models on a [PYNQ-Z2](http://www.pynq.io/board.html) board.


## Requirements

* Finn == 0.7
* Pytorch >= 1.8.1

## Installation

First, download [Pytorch armv7](https://github.com/KumaTea/pytorch-arm/releases/download/v1.8.1/torch-1.8.1-cp38-cp38-linux_armv7l.whl) and
[Torchvision armv7](https://github.com/KumaTea/pytorch-arm/releases/download/v1.8.1/torchvision-0.9.1-cp38-cp38-linux_armv7l.whl).

Then, run
```bash
pip install torch-1.8.1-cp38-cp38-linux_armv7l.whl
pip install torchvision-0.9.1-cp38-cp38-linux_armv7l.whl
```
on PYNQ-Z2 board.

Also, install bitstream
```bash
pip install bitstream
```

## Usage

First, connect a PYNQ-Z2 board and open a terminal.Then, clone the project:

```bash
git clone git@github.com:sefaburakokcu/finn-quantized-yolo.git
```
Then, download one of the deploy.zip file from the table below and extract. Copy _finn-accel.bit_, _finn-accel.hwh_ and _scale.npy_ into _src/deploy/bitfile/_.

**Model Definition**

Definition of LPYOLO architecture is given below.

![Model Definition](inputs/docs/lp_yolo_architecture.png)

**Pretrained Models**

| Models  | ONNX | Deploy |
| ------------- | ------------- | ------------- |
| 2W4A | [2w4a.onnx](https://1drv.ms/u/s!AoEINH-7w38TkwFlg_07Yhh76hPE?e=Ma1IWY) | [2w4a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38Tkwfd6XLDIm8k-EbH?e=Xww5yf) |
| 3W5A | [3w5a.onnx](https://1drv.ms/u/s!AoEINH-7w38Tkwau-ObdlbiQtmGV?e=mptSyU) | [3w5a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38TkwkBL6jLCCvWHIDN?e=UWkWm3) |
| 4W2A | [4w2a.onnx](https://1drv.ms/u/s!AoEINH-7w38TkwPBWHfqFpwRWxF9?e=SFYNHG) | [4w2a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38TkwijP2bavoCA64AF?e=E1JR1j) |
| 4W4A | [4w4a.onnx](https://1drv.ms/u/s!AoEINH-7w38TkwLx0_GK3lpJIZ9T?e=cKusXD) | [4w4a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38TkwrR9L7i4bVyI6iO?e=fSSZbW) |
| 6W4A | [6w4a.onnx](https://1drv.ms/u/s!AoEINH-7w38TkwRrcGTD_POag352?e=yDTjj0) | [6w4a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38Tkwu76ecp2F2UvGww?e=kilEft) |
| 8W3A | [8w3a.onnx](https://1drv.ms/u/s!AoEINH-7w38TkwV-1W_SFhbQ5-QZ?e=VRsJ98) | [8w3a_deploy.zip](https://1drv.ms/u/s!AoEINH-7w38TkwxIVbTOayliPFV1?e=hV9ucA) |

Note: All models have 8 bits input and 8 bits output precisions. xWyA indicates x bits for weights and y bits precision for activations.

**Training**

Please use the following [quantized-yolov5](https://github.com/sefaburakokcu/quantized-yolov5) repository for training quantized models.

**Deployment**

Please follow the steps in [End-to-End Deployment of LPYOLO: Low Precision YOLO for Face Detection on FPGA](https://medium.com/@bestamigunay1/end-to-end-deployment-of-lpyolo-low-precision-yolo-for-face-detection-on-fpga-13c3284ed14b).

**Inference**

Open _inference.ipynb_ for inference on images, _video_demo.ipynb_ for inference on a video under finn-quantized-yolo/src/deploy/ in jupyter-notebook.

## Citation

```
@inproceedings{Gunay_2022, series={EECSS’22},
   title={LPYOLO: Low Precision YOLO for Face Detection on FPGA},
   ISSN={2369-811X},
   url={http://dx.doi.org/10.11159/mvml22.108},
   DOI={10.11159/mvml22.108},
   booktitle={Proceedings of the 8th World Congress on Electrical Engineering and Computer Systems and Science},
   publisher={Avestia Publishing},
   author={Gunay, Bestami and Okcu, Sefa Burak and Bilge, Hasan Sakir},
   year={2022},
   month=jul, collection={EECSS’22} }
```

## Attribution and License

- **Original Authors & Upstream Repository:** Bestami Gunay, Sefa Burak Okcu, and Hasan Sakir Bilge — [`sefaburakokcu/finn-quantized-yolo`](https://github.com/sefaburakokcu/finn-quantized-yolo) and the companion training repository [`sefaburakokcu/quantized-yolov5`](https://github.com/sefaburakokcu/quantized-yolov5) (licensed under GNU GPL v3).
- **FINN Accelerator Driver:** Generated driver files under [`src/deploy/driver/`](src/deploy/driver/) (`driver.py`, `driver_base.py`) retain their original **Copyright (c) 2020 Xilinx, Inc.** BSD 3-Clause license header.
- **Repository Licensing:** The upstream `finn-quantized-yolo` repository does not include a separate root `LICENSE` file; all original author attributions, research citations, and embedded Xilinx copyright notices are preserved intact in this fork.


