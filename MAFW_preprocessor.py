# import os
# import cv2
# import numpy as np
# import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
# from tqdm import tqdm
# from pathlib import Path

# # --- CONFIGURATION ---
# INPUT_ROOT = "MAFW/data/clips"        
# OUTPUT_ROOT = "MAFW/processed_faces_tasks"
# MODEL_PATH = "detector.tflite"

# TARGET_SIZE = (224, 224)
# # MAFW specific: Higher smoothing because clips are from movies with lots of camera movement
# SMOOTHING_FACTOR = 0.8        
# # MAFW specific: Slightly tighter crop than MELD because movie faces are often clearer
# PAD_RATIO = 1.3              
# # ---------------------

# def get_smooth_box(new_box, old_box, factor):
#     if old_box is None: return new_box
#     return factor * new_box + (1 - factor) * old_box

# def process_mafw_video(input_path, output_path, detector):
#     cap = cv2.VideoCapture(str(input_path))
#     if not cap.isOpened(): return False, "Could not open video"

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     if fps <= 0 or np.isnan(fps): fps = 25.0

#     writer = None
#     last_box = None 
#     frames_written = 0
    
#     while True:
#         ret, frame = cap.read()
#         if not ret: break
        
#         # 1. Convert to MediaPipe Image
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
#         # 2. Detect
#         detection_result = detector.detect(mp_image)
        
#         if detection_result.detections:
#             # MAFW often has multiple actors. The detector sorts by confidence.
#             # Usually the most confident face is the one in focus (the speaker).
#             detection = detection_result.detections[0]
#             bbox = detection.bounding_box
            
#             # Tasks API returns pixels directly
#             current_box = np.array([bbox.origin_x, bbox.origin_y, bbox.width, bbox.height], dtype=np.float32)

#             # 3. Smoothing (Crucial for MAFW handheld shots)
#             if last_box is None: last_box = current_box
#             else: last_box = get_smooth_box(current_box, last_box, SMOOTHING_FACTOR)
            
#             # 4. Square Crop Calculation
#             bx, by, bw, bh = last_box.astype(int)
#             h, w, _ = frame.shape
            
#             # Center and Size
#             cx, cy = bx + bw // 2, by + bh // 2
#             square_size = int(max(bw, bh) * PAD_RATIO)
            
#             x1, y1 = cx - square_size // 2, cy - square_size // 2
#             x2, y2 = x1 + square_size, y1 + square_size
            
#             # Padding Calculation
#             pad_top, pad_bottom = max(0, -y1), max(0, y2 - h)
#             pad_left, pad_right = max(0, -x1), max(0, x2 - w)
            
#             crop_x1, crop_y1 = max(0, x1), max(0, y1)
#             crop_x2, crop_y2 = min(w, x2), min(h, y2)
            
#             face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            
#             # Apply Black Padding if needed
#             if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
#                 face_crop = cv2.copyMakeBorder(face_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
#             # 5. Resize and Write
#             try:
#                 final_frame = cv2.resize(face_crop, TARGET_SIZE)
#                 if writer is None:
#                     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#                     writer = cv2.VideoWriter(str(output_path), fourcc, fps, TARGET_SIZE)
#                 writer.write(final_frame)
#                 frames_written += 1
#             except: pass
            
#     cap.release()
#     if writer: writer.release()
        
#     if frames_written == 0:
#         if os.path.exists(output_path): os.remove(output_path)
#         return False, "No faces detected"
        
#     return True, "Success"

# def main():
#     if not os.path.exists(MODEL_PATH):
#         print(f"ERROR: Model file '{MODEL_PATH}' not found.")
#         print("Run: wget -O detector.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
#         return

#     print("--- Processing MAFW (MediaPipe Tasks API) ---")
    
#     # Initialize Detector
#     base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
#     options = vision.FaceDetectorOptions(base_options=base_options)
#     detector = vision.FaceDetector.create_from_options(options)

#     # Recursive Search
#     input_path_obj = Path(INPUT_ROOT)
#     video_files = list(input_path_obj.rglob("*.mp4")) + list(input_path_obj.rglob("*.avi"))
#     print(f"Found {len(video_files)} clips in {INPUT_ROOT}")
    
#     error_log = []
    
#     for input_video_path in tqdm(video_files):
#         relative_path = input_video_path.relative_to(INPUT_ROOT)
#         output_video_path = Path(OUTPUT_ROOT) / relative_path
        
#         if output_video_path.exists(): continue
#         output_video_path.parent.mkdir(parents=True, exist_ok=True)
        
#         try:
#             success, msg = process_mafw_video(input_video_path, output_video_path, detector)
#             if not success:
#                 error_log.append(f"{input_video_path.name}: {msg}")
#         except Exception as e:
#             error_log.append(f"{input_video_path.name}: {e}")

#     if error_log:
#         print(f"\nCompleted with {len(error_log)} issues.")
#         with open("mafw_errors.txt", "w") as f:
#             f.write("\n".join(error_log))

# if __name__ == "__main__":
#     main()

import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm
from pathlib import Path

# --- CONFIGURATION ---
INPUT_ROOT = "MAFW/"        
OUTPUT_ROOT = "MAFW/processed_faces_tracked"
MODEL_PATH = "detector.tflite"

TARGET_SIZE = (224, 224)
SMOOTHING_FACTOR = 0.8
PAD_RATIO = 1.3              
# ---------------------

def calculate_iou(boxA, boxB):
    """
    Calculate Intersection over Union (IoU) between two boxes.
    box = [x, y, w, h]
    """
    # Convert [x, y, w, h] to [x1, y1, x2, y2]
    xA_1, yA_1 = boxA[0], boxA[1]
    xA_2, yA_2 = boxA[0] + boxA[2], boxA[1] + boxA[3]
    
    xB_1, yB_1 = boxB[0], boxB[1]
    xB_2, yB_2 = boxB[0] + boxB[2], boxB[1] + boxB[3]

    # Intersection coordinates
    xi_1 = max(xA_1, xB_1)
    yi_1 = max(yA_1, yB_1)
    xi_2 = min(xA_2, xB_2)
    yi_2 = min(yA_2, yB_2)

    # Area of intersection
    inter_width = max(0, xi_2 - xi_1)
    inter_height = max(0, yi_2 - yi_1)
    inter_area = inter_width * inter_height

    # Area of union
    boxA_area = boxA[2] * boxA[3]
    boxB_area = boxB[2] * boxB[3]
    union_area = boxA_area + boxB_area - inter_area

    if union_area == 0: return 0
    return inter_area / union_area

def get_smooth_box(new_box, old_box, factor):
    if old_box is None: return new_box
    return factor * new_box + (1 - factor) * old_box

def process_video_with_tracking(input_path, output_path, detector):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened(): return False, "Could not open video"

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps): fps = 25.0

    writer = None
    last_box = None 
    frames_written = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        detection_result = detector.detect(mp_image)
        
        selected_box = None
        
        if detection_result.detections:
            # Convert ALL detections to our [x, y, w, h] format
            candidates = []
            for det in detection_result.detections:
                bbox = det.bounding_box
                box_np = np.array([bbox.origin_x, bbox.origin_y, bbox.width, bbox.height], dtype=np.float32)
                candidates.append(box_np)
            
            # --- TRACKING LOGIC ---
            if last_box is None:
                # FIRST FRAME: Pick the largest face
                # (Heuristic: Main actor is usually the biggest face in the shot)
                areas = [c[2] * c[3] for c in candidates]
                largest_idx = np.argmax(areas)
                selected_box = candidates[largest_idx]
            else:
                # SUBSEQUENT FRAMES: Pick the face closest to previous box (Highest IoU)
                ious = [calculate_iou(last_box, c) for c in candidates]
                max_iou_idx = np.argmax(ious)
                max_iou = ious[max_iou_idx]
                
                if max_iou > 0.1: 
                    # We found a matching face (overlap > 10%)
                    selected_box = candidates[max_iou_idx]
                else:
                    # LOST TRACK: The face jumped too far or disappeared.
                    # Option A: Reset to largest face (assume scene cut)
                    # Option B: Keep waiting (return None for this frame)
                    
                    # For MAFW clips, scene cuts are rare within a clip. 
                    # It's safer to skip this frame than to jump to a random background person.
                    selected_box = None 
                    # Note: If you want to handle hard cuts, uncomment below:
                    # areas = [c[2] * c[3] for c in candidates]
                    # selected_box = candidates[np.argmax(areas)]

        # --- PROCESSING ---
        if selected_box is not None:
            # Smoothing
            if last_box is None: last_box = selected_box
            else: last_box = get_smooth_box(selected_box, last_box, SMOOTHING_FACTOR)
            
            # Crop Logic
            bx, by, bw, bh = last_box.astype(int)
            h, w, _ = frame.shape
            
            cx, cy = bx + bw // 2, by + bh // 2
            square_size = int(max(bw, bh) * PAD_RATIO)
            
            x1, y1 = cx - square_size // 2, cy - square_size // 2
            x2, y2 = x1 + square_size, y1 + square_size
            
            pad_top, pad_bottom = max(0, -y1), max(0, y2 - h)
            pad_left, pad_right = max(0, -x1), max(0, x2 - w)
            
            crop_x1, crop_y1 = max(0, x1), max(0, y1)
            crop_x2, crop_y2 = min(w, x2), min(h, y2)
            
            face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            
            if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
                face_crop = cv2.copyMakeBorder(face_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
            try:
                final_frame = cv2.resize(face_crop, TARGET_SIZE)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(str(output_path), fourcc, fps, TARGET_SIZE)
                writer.write(final_frame)
                frames_written += 1
            except: pass
            
    cap.release()
    if writer: writer.release()
        
    if frames_written == 0:
        if os.path.exists(output_path): os.remove(output_path)
        return False, "No faces tracked"
        
    return True, "Success"

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file '{MODEL_PATH}' not found.")
        return

    print("--- Processing MAFW with Identity Tracking ---")
    
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceDetectorOptions(base_options=base_options)
    detector = vision.FaceDetector.create_from_options(options)

    input_path_obj = Path(INPUT_ROOT)
    video_files = list(input_path_obj.rglob("*.mp4")) + list(input_path_obj.rglob("*.avi"))
    
    for input_video_path in tqdm(video_files):
        relative_path = input_video_path.relative_to(INPUT_ROOT)
        output_video_path = Path(OUTPUT_ROOT) / relative_path
        
        if output_video_path.exists(): continue
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            process_video_with_tracking(input_video_path, output_video_path, detector)
        except Exception as e:
            print(f"Error {input_video_path.name}: {e}")

if __name__ == "__main__":
    main()