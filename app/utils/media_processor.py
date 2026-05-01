import cv2
import base64
import numpy as np
import os

def base64_to_cv2(base64_string: str) -> np.ndarray:
    """
    Convert a WebRTC base64 data URL to an OpenCV BGR image matrix.
    """
    # Remove prefix like "data:image/jpeg;base64,"
    encoded_data = base64_string.split(',')[1] if ',' in base64_string else base64_string
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def extract_frames_from_video(video_path: str, interval_sec: float = None, max_frames: int = None) -> list:
    """
    Extract frames from an MP4 video at a specified interval.
    Returns a list of OpenCV image arrays.
    """
    if interval_sec is None:
        interval_sec = float(os.getenv("AAS_VIDEO_FRAME_INTERVAL_SEC", "0.5"))
    if max_frames is None:
        max_frames = int(os.getenv("AAS_VIDEO_MAX_FRAMES", "48"))

    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if fps == 0 or np.isnan(fps):
        fps = 30.0 # fallback
        
    frame_interval = max(1, int(fps * interval_sec))
    
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if count % frame_interval == 0:
            frames.append(frame)
            if len(frames) >= max_frames:
                break
            
        count += 1
        
    cap.release()
    return frames
