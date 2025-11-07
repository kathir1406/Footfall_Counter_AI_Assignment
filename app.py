import streamlit as st
import tempfile
import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
from sklearn.cluster import KMeans
from collections import defaultdict, deque

st.title("   Football Player Tracking – Team Color Detection (K-Means), Ball Detection & Trails")

uploaded_file = st.file_uploader("Upload match video", type=["mp4","mkv","mov","avi"])

def detect_team_kmeans(crop):
    crop = cv2.resize(crop, (40, 40))
    pixels = crop.reshape(-1, 3)
    kmeans = KMeans(n_clusters=2, n_init=5)
    kmeans.fit(pixels)
    colors = kmeans.cluster_centers_
    c1, c2 = colors[0], colors[1]

    # Choose dominant
    dominant = c1 if np.sum(np.abs(c1)) > np.sum(np.abs(c2)) else c2
    b, g, r = dominant

    # Team Rules (Adjust threshold per match if needed)
    if b > r + 35:
        return "BLUE"
    elif r > b + 35:
        return "RED/WHITE"
    else:
        return "UNKNOWN"


if uploaded_file:
    temp = tempfile.NamedTemporaryFile(delete=False)
    temp.write(uploaded_file.read())
    video_path = temp.name

    player_model = YOLO("yolov8n.pt")
    ball_model = YOLO("yolov8n.pt")  # YOLO normally detects ball as class 32
    tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.2)

    cap = cv2.VideoCapture(video_path)
    st_frame = st.empty()

    width = int(cap.get(3))
    height = int(cap.get(4))
    mid_x = width // 2

    count_left, count_right = 0, 0
    counted_L, counted_R = set(), set()

    trails = defaultdict(lambda: deque(maxlen=20))  # for movement trails

    while True:
        ret, frame = cap.read()
        if not ret:
            break   # ✅ NO LOOP

        results = player_model(frame, verbose=False)[0]

        dets = []
        for box in results.boxes:
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                dets.append([x1, y1, x2, y2, conf])

        if len(dets) == 0:
            st_frame.image(frame, channels="BGR")
            continue

        tracks = tracker.update(np.array(dets))

        # Detect Ball
        ball_results = ball_model(frame, verbose=False)[0]
        for b in ball_results.boxes:
            if int(b.cls[0]) == 32:  # 'sports ball'
                bx1, by1, bx2, by2 = map(int, b.xyxy[0])
                cx = (bx1 + bx2) // 2
                cy = (by1 + by2) // 2
                cv2.circle(frame, (cx, cy), 12, (0,255,255), -1)
                cv2.putText(frame, "BALL", (bx1, by1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        team_count = {"BLUE": 0, "RED/WHITE": 0, "UNKNOWN": 0}

        for x1, y1, x2, y2, track_id in tracks:
            track_id = int(track_id)

            # Clamp BBox to frame
            x1c = max(0, min(int(x1), frame.shape[1]-1))
            y1c = max(0, min(int(y1), frame.shape[0]-1))
            x2c = max(0, min(int(x2), frame.shape[1]-1))
            y2c = max(0, min(int(y2), frame.shape[0]-1))

            crop = frame[y1c:y2c, x1c:x2c]

            if crop.size > 0:
                team = detect_team_kmeans(crop)
            else:
                team = "UNKNOWN"

            team_count[team] += 1

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            trails[track_id].append((cx, cy))

            if cx < mid_x and track_id not in counted_L:
                count_left += 1
                counted_L.add(track_id)
            elif cx > mid_x and track_id not in counted_R:
                count_right += 1
                counted_R.add(track_id)

            color = (255,0,0) if team == "BLUE" else (0,0,255) if team == "RED/WHITE" else (0,255,255)

            cv2.rectangle(frame, (x1c,y1c), (x2c,y2c), color, 2)
            cv2.putText(frame, f"{team}-{track_id}", (x1c, y1c-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Trails
            for i in range(1, len(trails[track_id])):
                cv2.line(frame, trails[track_id][i-1], trails[track_id][i], (0,255,0), 2)

        cv2.line(frame, (mid_x, 0), (mid_x, height), (0,255,255), 3)

        cv2.putText(frame, f"Left→Right: {count_right}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
        cv2.putText(frame, f"Right→Left: {count_left}", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.putText(frame, f"BLUE Team: {team_count['BLUE']}", (20,130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)
        cv2.putText(frame, f"RED/WHITE Team: {team_count['RED/WHITE']}", (20,165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        st_frame.image(frame, channels="BGR")

    cap.release()
    st.success("✅ Video Finished — No Looping")
