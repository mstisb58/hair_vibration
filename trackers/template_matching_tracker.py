# -*- coding: utf-8 -*-
import cv2
import numpy as np
from .base_tracker import BaseTracker

class TemplateMatchingTracker(BaseTracker):
    """
    Tracking logic using classical Template Matching.
    This method is effective for tracking objects with a consistent appearance
    against a relatively stable background. It is not robust to scale or rotation changes.
    """

    def track(self, video_path, start_frame, roi, options, progress_callback):
        """
        Tracks an object using template matching.
        """
        # --- Step 1: Safely get the template from the start frame ---
        cap_template = cv2.VideoCapture(video_path)
        if not cap_template.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")
        
        cap_template.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
        ret, first_frame = cap_template.read()
        if not ret:
            cap_template.release()
            raise IOError("Could not read the starting frame to create a template.")
        
        # Create the template from the user's ROI
        x, y, w, h = [int(v) for v in roi]
        template = first_frame[y:y+h, x:x+w]
        
        # Release the first capture object
        cap_template.release()
        
        if template.size == 0:
            raise ValueError("The selected ROI is empty or invalid.")

        # --- Step 2: Start the main tracking loop with a new capture object ---
        cap_track = cv2.VideoCapture(video_path)
        if not cap_track.isOpened():
            raise IOError(f"Cannot open video file for tracking: {video_path}")

        # --- ROBUSTNESS FIX: Manually advance to the start_frame ---
        # This is more reliable than cap.set() across different video formats.
        for i in range(start_frame - 1):
            ret = cap_track.grab() # Use grab() for efficiency as we don't need the frame data
            if not ret:
                cap_track.release()
                raise IOError(f"Failed to advance to the start frame ({start_frame}). Video may be shorter.")

        total_frames = options.get('total_frames', 0)
        frame_number = start_frame - 1
        local_history = []
        progress_counter = 0
        
        search_window_factor = 2.0
        last_known_pos = (x, y)

        while cap_track.isOpened():
            ret, frame = cap_track.read()
            if not ret:
                break
            
            frame_number += 1
            progress_counter += 1

            search_h, search_w = int(h * search_window_factor), int(w * search_window_factor)
            top_left_x = max(0, int(last_known_pos[0] - (search_w - w) / 2))
            top_left_y = max(0, int(last_known_pos[1] - (search_h - h) / 2))
            
            search_region = frame[top_left_y : top_left_y + search_h, top_left_x : top_left_x + search_w]

            if search_region.size == 0:
                success = False
            else:
                res = cv2.matchTemplate(search_region, template, cv2.TM_CCOEFF_NORMED)
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
                
                correlation_threshold = 0.7 
                if max_val >= correlation_threshold:
                    success = True
                    match_x = top_left_x + max_loc[0]
                    match_y = top_left_y + max_loc[1]
                    last_known_pos = (match_x, match_y)
                else:
                    success = False

            if success:
                center_x = last_known_pos[0] + w / 2
                center_y = last_known_pos[1] + h / 2
                local_history.append([frame_number, center_x, center_y, w, h])
            else:
                local_history.append([frame_number, None, None, None, None])

            if progress_callback:
                progress_callback(progress_counter)
        
        cap_track.release()
        return local_history
