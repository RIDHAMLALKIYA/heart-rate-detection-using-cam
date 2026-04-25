import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt
import time

# ----------------- Parameters -----------------
BUFFER_SIZE = 900        # ~30 s at 30 FPS
LOWCUT = 0.8
HIGHCUT = 3.0
FS = 30
# ----------------------------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False,
                                            max_num_faces=1,
                                            refine_landmarks=True,
                                            min_detection_confidence=0.5,
                                            min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
print("Press Q to quit after 15–30 seconds of recording")

rgb_buffer = deque(maxlen=BUFFER_SIZE)  # store [R,G,B] per frame
time_buffer = deque(maxlen=BUFFER_SIZE)

# --- Bandpass filter ---
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=LOWCUT, highcut=HIGHCUT, fs=FS, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # Larger ROIs
        forehead_points = [landmarks[i] for i in [9,10,338,297,332,284,151,162]]
        left_cheek_points = [landmarks[i] for i in [50,101,118,117,123,93,132]]
        right_cheek_points = [landmarks[i] for i in [280,330,349,350,357,365,382]]

        def roi_mean_rgb(points):
            xs = [int(p.x * w) for p in points]
            ys = [int(p.y * h) for p in points]
            x1, x2 = max(min(xs)-10,0), min(max(xs)+10,w)
            y1, y2 = max(min(ys)-10,0), min(max(ys)+10,h)
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return np.array([0,0,0])
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            return np.mean(roi.reshape(-1,3), axis=0)  # RGB mean

        rgb_forehead = roi_mean_rgb(forehead_points)
        rgb_left = roi_mean_rgb(left_cheek_points)
        rgb_right = roi_mean_rgb(right_cheek_points)

        # Store RGB mean per frame
        mean_rgb = (rgb_forehead + rgb_left + rgb_right)/3
        rgb_buffer.append(mean_rgb)
        time_buffer.append(time.time() - start_time)

    cv2.imshow("Face ROI Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --- POS processing AFTER quit ---
if len(rgb_buffer) > FS*5:
    rgb_array = np.array(rgb_buffer)  # shape (n_frames,3)
    times = np.array(time_buffer)

    # 1. Normalize
    rgb_mean = np.mean(rgb_array, axis=0)
    rgb_normalized = rgb_array / (rgb_mean + 1e-6)

    # 2. POS projection (Assuming rgb_normalized is [B, G, R])
    B = rgb_normalized[:,0]
    G = rgb_normalized[:,1]
    R = rgb_normalized[:,2]
    X = 3*R - 2*G
    Y = 1.5*R + G - 1.5*B
    pos_signal = X - np.mean(X) - (Y - np.mean(Y))

    # 3. Dynamic FPS calculation
    actual_fs = len(times) / (times[-1] - times[0])
    print(f"Detected actual FPS: {actual_fs:.2f}")

    # 4. Bandpass filter
    filtered = bandpass_filter(pos_signal, fs=actual_fs)

    # 5. Peak detection (distance allows up to ~171 BPM)
    peaks, _ = find_peaks(filtered, distance=actual_fs*0.35)
    if len(peaks) > 1:
        intervals = np.diff(times[peaks])
        bpm = 60 / np.mean(intervals)
        print(f"Estimated Heart Rate: {int(bpm)} BPM")
    else:
        bpm = 0
        print("Not enough peaks detected for BPM estimation")

    # 5. Plot waveform
    plt.figure(figsize=(10,4))
    plt.plot(times - times[0], filtered, color='blue', label="Filtered POS Signal")
    if len(peaks) > 0:
        plt.plot(times[peaks]-times[0], filtered[peaks], "rx", label="Peaks")
    plt.title(f"Heart Rate Waveform (Estimated BPM: {int(bpm)})")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized Signal")
    plt.legend()
    plt.show()
else:
    print("Signal too short for BPM calculation")