import cv2
import streamlit as st
from ultralytics import YOLO
import tempfile
import os
import pandas as pd

# -------------------------------
# Load YOLO model (update this variable with your model weights)
# -------------------------------
YOLO_MODEL_PATH = "yolo11n.pt"  # <--- change this
model = YOLO(YOLO_MODEL_PATH)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("YOLO Video Processing Dashboard")

# Upload video
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

# Session states
if "video_processed" not in st.session_state:
    st.session_state.video_processed = False
if "yolo_data" not in st.session_state:
    st.session_state.yolo_data = []

if uploaded_video is not None and not st.session_state.video_processed:
    # Save video temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)

    stframe = st.empty()
    yolo_results = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO on frame
        results = model(frame)

        # Draw detections + reference lines
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                # Save detection data
                yolo_results.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                     "cls": cls, "conf": conf})

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw reference lines
        h, w, _ = frame.shape
        cv2.line(frame, (w // 3, 0), (w // 3, h), (0, 0, 255), 2)
        cv2.line(frame, (2 * w // 3, 0), (2 * w // 3, h), (0, 0, 255), 2)

        # Show frame
        stframe.image(frame, channels="BGR", use_container_width=True)

    cap.release()
    os.unlink(video_path)

    # Save YOLO detections to session state
    st.session_state.yolo_data = yolo_results
    st.session_state.video_processed = True
    st.success("✅ Video processing complete! Now provide user input below.")

# -------------------------------
# After video ends → ask user for input
# -------------------------------
if st.session_state.video_processed:
    st.subheader("User Input for Formula")

    user_val1 = st.number_input("Enter User Value 1", min_value=0.0, step=1.0)
    user_val2 = st.number_input("Enter User Value 2", min_value=0.0, step=1.0)

    if st.button("Calculate CPS and Tclear"):
        # Example formula (replace with yours)
        cps = (user_val1 + len(st.session_state.yolo_data)) / (user_val2 + 1)
        tclear = (user_val1 * user_val2) / (len(st.session_state.yolo_data) + 1)

        st.metric("CPS Score", round(cps, 2))
        st.metric("Tclear Time", round(tclear, 2))

        # Show YOLO data table
        df = pd.DataFrame(st.session_state.yolo_data)
        st.dataframe(df)
