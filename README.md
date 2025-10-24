# Abandoned Object Detection (AOD)

A real-time computer vision system that detects abandoned objects in video streams using YOLO object detection and background subtraction techniques.

## What it does

- **Detects people and objects** using YOLO v9 model
- **Identifies abandoned items** by tracking stationary objects over time
- **Distinguishes attended vs unattended objects** by analyzing person-object associations
- **Provides real-time alerts** for security applications

## Features

- Real-time processing of video streams and images
- Person-object association to determine if objects are being carried
- Background subtraction for robust stationary object detection
- Adaptive background modeling with SSIM-based updates
- Multi-frame temporal analysis for stability verification
- Cross-platform support (Windows, macOS, Linux)

## Requirements

### System Requirements
- Go 1.23.4 or later
- OpenCV 4.x
- ONNX Runtime
- At least 4GB RAM (for YOLO model)

### Dependencies
- `gocv.io/x/gocv` - Go OpenCV bindings
- `github.com/yalue/onnxruntime_go` - ONNX Runtime for Go
- `gonum.org/v1/gonum` - Scientific computing

## Basic Usage

- Add the test video path to main.go

```bash
go run main.go
```

The system will:
- Load the test video from the specified path in main.go
- Process it through the detection pipeline
- Save results to `live_video_output/result.jpg`

## File Structure

```
AOD/
├── main.go                           # Main application entry point
├── go.mod                           # Go module definition
├── models/
│   └── yolov9m_new.onnx            # YOLO v9 model file
├── src/person/
│   ├── person.go                    # Person detection and YOLO inference
│   ├── StationaryObjectDetector.go # Main detection pipeline
│   ├── Background.go               # Background modeling
│   ├── HeavyObject.go             # Heavy object classification
│   ├── ObjectTacker&PersonRemover.go # Object tracking
│   ├── onnx_utils.go              # ONNX utilities
│   └── preProcess.go              # Image preprocessing
├── third_party/                    # ONNX Runtime libraries
└── live_video_output/             # Output directory
```
