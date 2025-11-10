# -*- coding: utf-8 -*-
from abc import ABC, abstractmethod

class BaseTracker(ABC):
    """
    Abstract base class for all tracking logic implementations.
    Ensures that every tracker has a consistent interface.
    """

    @abstractmethod
    def track(self, video_path, start_frame, roi, options, progress_callback):
        """
        Performs tracking on a video.

        Args:
            video_path (str): Path to the video file.
            start_frame (int): Frame number to start tracking from.
            roi (tuple): The (x, y, w, h) of the selected region of interest.
            options (dict): A dictionary of tracking parameters 
                           (e.g., 'conf', 'tracker_type', 'device', 'total_frames').
            progress_callback (function): A function to call to update the UI's progress bar.
                                          It should accept one argument: the current progress value.

        Returns:
            list: A list of tracking history records. Each record is a list:
                  [frame_number, x, y, width, height] or [frame_number, None, None, None, None]
        """
        pass
