# -*- coding: utf-8 -*-
import cv2
from .base_tracker import BaseTracker

class CsrtTracker(BaseTracker):
    """
    Tracking logic implementation using OpenCV's CSRT tracker.
    This is a classical, non-deep-learning tracker known for its accuracy.
    """

    def track(self, video_path, start_frame, roi, options, progress_callback):
        """
        Tracks an object using CSRT starting from a specific frame.
        """
        try:
            tracker = cv2.TrackerCSRT_create()
        except AttributeError:
            raise ImportError("Your OpenCV version might not have CSRT. Try 'pip install opencv-contrib-python'.")

        # Get the initial frame to initialize the tracker
        cap_init = cv2.VideoCapture(video_path)
        if not cap_init.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")
            
        cap_init.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
        ret, first_frame = cap_init.read()
        if not ret:
            cap_init.release()
            raise IOError("Could not read the starting frame to create a template.")
        
        tracker.init(first_frame, roi)
        cap_init.release()

        # Start the main tracking loop
        cap_track = cv2.VideoCapture(video_path)
        if not cap_track.isOpened():
            raise IOError(f"Cannot open video file for tracking: {video_path}")

        # ROBUSTNESS FIX: Manually advance to the start_frame
        for i in range(start_frame - 1):
            ret = cap_track.grab()
            if not ret:
                cap_track.release()
                raise IOError(f"Failed to advance to the start frame ({start_frame}). Video may be shorter.")

        frame_number = start_frame - 1
        local_history = []
        progress_counter = 0

        while cap_track.isOpened():
            ret, frame = cap_track.read()
            if not ret:
                break
            
            frame_number += 1
            progress_counter += 1

            success, box = tracker.update(frame)

            if success:
                x, y, w, h = [int(v) for v in box]
                center_x = x + w / 2
                center_y = y + h / 2
                local_history.append([frame_number, center_x, center_y, w, h])
            else:
                local_history.append([frame_number, None, None, None, None])

            if progress_callback:
                progress_callback(progress_counter)
        
        cap_track.release()
        return local_history
