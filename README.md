# SEMANTIC-DRIVEN-TRAFFIC-MONITORING-FOR-5G-URLLC
A semantic-driven traffic monitoring system for 5G Ultra-Reliable Low-Latency Communication (URLLC), using video processing, MSE-based significant frame selection, PCA for feature extraction, and Gaussian Process Regression (GPR) for vehicle count prediction.
# SEMANTIC-DRIVEN TRAFFIC MONITORING FOR 5G URLLC

## 1. Project Overview

Semantic-Driven Traffic Monitoring for 5G Ultra-Reliable Low-Latency Communication (URLLC) is a traffic monitoring project that processes traffic video data, identifies significant video frames, extracts meaningful features using Principal Component Analysis (PCA), and predicts vehicle counts using Gaussian Process Regression (GPR).

The project focuses on reducing the amount of information required for communication by selecting significant frames and extracting compact feature representations before transmitting information over an IP network.

The system is organized into two main sections:

- **Transmitter Section:** Video acquisition, frame processing, significant frame selection, feature extraction and data transmission.
- **Receiver Section:** Data reception, model processing, vehicle count prediction and result visualization.

## 2. Project Objectives

- Process traffic videos and extract frames at 15 FPS.
- Convert video frames into grayscale images.
- Normalize image pixel values.
- Generate overlapping frame windows.
- Calculate Mean Squared Error (MSE) between consecutive frames.
- Identify significant frames using local MSE peaks.
- Select 25 significant frames from each window.
- Apply PCA for dimensionality reduction.
- Generate compact feature vectors.
- Train Gaussian Process Regression models for vehicle count prediction.
- Communicate processed traffic information between transmitter and receiver.
- Display predicted vehicle counts and evaluate model performance.

## 3. System Architecture

The overall project workflow is:

```text
                 TRAFFIC VIDEO
                       |
                       v
              VIDEO FRAME EXTRACTION
                    (15 FPS)
                       |
                       v
              GRAYSCALE CONVERSION
                       |
                       v
                NORMALIZATION
                   (Pixel/255)
                       |
                       v
              FRAME WINDOW GENERATION
                (75 Frames/Window)
                       |
                       v
               CONSECUTIVE FRAME MSE
                       |
                       v
                LOCAL PEAK DETECTION
                       |
                       v
              SIGNIFICANT FRAME SELECTION
                 (25 Frames/Window)
                       |
                       v
             PCA FEATURE EXTRACTION
                       |
                       v
              FEATURE REPRESENTATION
                 (350 Features)
                       |
                       v
              TRANSMITTER COMMUNICATION
                       |
                       v
                RECEIVER SECTION
                       |
                       v
               GPR MODEL PREDICTION
                       |
                       v
               VEHICLE COUNT OUTPUT
                       |
                       v
               PERFORMANCE EVALUATION
                  (MSE, RMSE, MAE)
```

## 4. Methodology

### 4.1 Video Frame Extraction

The input traffic video is processed to extract frames at 15 frames per second (FPS).

### 4.2 Grayscale Conversion

The extracted frames are converted from colour images into grayscale images to simplify image processing.

### 4.3 Image Normalization

Pixel values are normalized by dividing each pixel value by 255.

This converts pixel values from the range 0–255 into the range 0–1.

### 4.4 Frame Window Generation

The video frames are divided into windows containing 75 consecutive frames.

A stride of 50 frames is used, resulting in an overlap of 25 frames between consecutive windows.

### 4.5 MSE Calculation

Mean Squared Error is calculated between consecutive frames to measure changes in the traffic scene.

### 4.6 Significant Frame Selection

Local peaks in the MSE sequence are identified.

Five significant peak locations are selected. Two frames before and two frames after each selected peak are included, producing 25 significant frames per window.

### 4.7 PCA Feature Extraction

Principal Component Analysis is applied to reduce the dimensionality of the selected frames.

- Image resolution: 720 × 1280 pixels.
- Pixels per frame: 921,600.
- PCA components per frame: 14.
- Significant frames per window: 25.
- Final feature vector: 25 × 14 = 350 features.

### 4.8 Gaussian Process Regression

Gaussian Process Regression is used to predict vehicle counts based on the extracted feature vectors.

The training implementation contains separate prediction models for the vehicle categories configured in the selected training script.

### 4.9 Performance Evaluation

The prediction results are evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

## 5. Dataset Configuration

| Parameter | Value |
|---|---|
| Video frame rate | 15 FPS |
| Image resolution | 720 × 1280 |
| Image format for processing | Grayscale |
| Normalization | Pixel value / 255 |
| Frames per window | 75 |
| Window stride | 50 |
| Overlapping frames | 25 |
| Significant frames | 25 |
| PCA components per frame | 14 |
| Features per window | 350 |
| Total windows | 200 |
| Training windows | 100 |
| Validation windows | 50 |
| Testing windows | 50 |

## 6. Vehicle Categories

The main training pipeline in `train_model.py` uses the following categories:

1. Cars
2. Bikes
3. ARW
4. Bus
5. LCV
6. Truck
7. Bicycle
8. Pedestrian
9. Tractor
10. Lorry

Vehicle counts are obtained through manual annotation of the prepared video windows.

## 7. Project Folder Structure

```text
SEMANTIC-DRIVEN-TRAFFIC-MONITORING-FOR-5G-URLLC/
│
├── transmitter.py
├── receiver.py
├── train_model.py
├── send_data.py
├── get_data.py
├── broadcast.py
├── common.py
├── show_camera.py
│
├── model.png
├── phase1.png
│
├── README.md
├── LICENSE
└── .gitignore
```

### Description of Python Files

| File | Description |
|---|---|
| `transmitter.py` | Extracts significant frames and sends them to the TCP receiver. |
| `receiver.py` | Receives significant frames, prepares data, trains PCA/GPR models and performs prediction. |
| `train_model.py` | Prepares the video dataset, performs PCA feature extraction and trains the GPR-based model. |
| `send_data.py` | Processes traffic windows and sends compact kernel feature vectors using UDP. |
| `get_data.py` | Receives UDP packets and predicts vehicle counts with live graphs. |
| `broadcast.py` | Provides a web dashboard for displaying received vehicle counts. |
| `common.py` | Contains shared video processing, MSE, frame selection, PCA feature and prediction utilities. |
| `show_camera.py` | Displays local traffic video with predicted vehicle counts. |





## 8. License

This project is licensed under the MIT License. Refer to the `LICENSE` file for details.

## 9. Author

**Yogananda**

Project: Semantic-Driven Traffic Monitoring for 5G URLLC

---

*This repository contains the Python source code and supporting resources for the project.*
