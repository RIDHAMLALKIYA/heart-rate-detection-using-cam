# Heart Rate Detection (Remote Photoplethysmography)

This project uses a webcam to detect a person's heart rate in real-time using the **POS (Plane-Orthogonal-to-Skin)** algorithm and facial landmark tracking via **MediaPipe**.

## Features
- Real-time face tracking and ROI (Region of Interest) extraction.
- Signal processing using POS algorithm for robust heart rate estimation.
- Dynamic FPS calculation for accurate filtering.
- Visual feedback with ROIs and heart rate waveform plot.

## Installation

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the script:
   ```bash
   python HRdetection-1.py
   ```
2. Keep your face steady in front of the camera for 15-30 seconds.
3. Press **'Q'** to stop recording and see the results.

## Requirements
- Python 3.x
- Webcam
- Dependencies listed in `requirements.txt`
