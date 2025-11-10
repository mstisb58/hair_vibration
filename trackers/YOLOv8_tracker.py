# -*- coding: utf-8 -*-
import cv2
from ultralytics import YOLO
from .base_tracker import BaseTracker

class YoloV8Tracker(BaseTracker):
    """
    Tracking logic implementation using YOLOv8.
    This version uses the most robust method by processing the video stream 
    and manually handling the logic to avoid argument conflicts with the library.
    """
    def __init__(self):
        self.model = None

    def track(self, video_path, start_frame, roi, options, progress_callback):
        """
        Tracks an object using YOLOv8 by processing the video stream directly.
        """
        if self.model is None:
            self.model = YOLO('yolo/yolov8n.pt')

        # --- Get tracker parameters from options ---
        conf = options.get('conf', 0.25)
        device = options.get('device', 'cpu')
        
        local_history = []
        tracked_id = None
        
        # --- Call model.track() with ONLY the source and essential stream arguments ---
        # This is the most stable way to use the tracker on a video file.
        results_generator = self.model.track(
            source=video_path, 
            stream=True, 
            persist=True, 
            device=device,
            verbose=False # Keep this to prevent excessive console output
        )

        frame_number = 0
        
        for results in results_generator:
            frame_number += 1
            
            # Manually skip frames until we reach the desired start_frame
            if frame_number < start_frame:
                continue

            # This is the first frame to process (the start_frame)
            if tracked_id is None:
                # On the first frame, we identify the object to track based on the ROI
                boxes = results.boxes.xywh.cpu()
                track_ids = results.boxes.id
                confidences = results.boxes.conf.cpu()

                if track_ids is not None:
                    best_iou = 0
                    for i, box in enumerate(boxes):
                        # Apply confidence threshold manually
                        if confidences[i] < conf:
                            continue

                        x, y, w, h = box.tolist()
                        det_box = (int(x-w/2), int(y-h/2), int(w), int(h))
                        
                        roi_x1, roi_y1, roi_w, roi_h = roi
                        det_x1, det_y1, det_w, det_h = det_box
                        
                        inter_x1 = max(roi_x1, det_x1); inter_y1 = max(roi_y1, det_y1)
                        inter_x2 = min(roi_x1 + roi_w, det_x1 + det_w); inter_y2 = min(roi_y1 + roi_h, det_y1 + det_h)
                        
                        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                        union_area = (roi_w * roi_h) + (det_w * det_h) - inter_area
                        iou = inter_area / union_area if union_area > 0 else 0
                        
                        if iou > best_iou:
                            best_iou, tracked_id = iou, int(track_ids[i])

            # After the ID is found, track it in subsequent frames
            found = False
            if tracked_id is not None and results.boxes.id is not None:
                for i, box in enumerate(results.boxes.xywh.cpu()):
                    if int(results.boxes.id[i]) == tracked_id:
                        x, y, w, h = box.tolist()
                        local_history.append([frame_number, x, y, w, h])
                        found = True
                        break
            
            # If the tracked_id was set but the object was not found in the current frame,
            # or if no ID was ever found, record a failure for this frame.
            if (tracked_id is not None and not found) or (tracked_id is None and frame_number >= start_frame):
                 local_history.append([frame_number, None, None, None, None])

            if progress_callback:
                progress_value = frame_number - start_frame + 1
                progress_callback(progress_value)

        return local_history
