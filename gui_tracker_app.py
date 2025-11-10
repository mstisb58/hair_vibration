# env:py
# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk, ImageDraw
import threading
import os
import platform
import importlib
import inspect
from collections import deque
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
# --- メインアプリケーションクラス ---
class VideoTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Video Tracker")
        self.root.geometry("1200x800")

        self.video_path = None
        self.track_history = []
        self.roi = None
        self.current_frame_pil = None
        self.is_tracking = False
        self.cap = None
        self.total_frames = 0
        self.current_frame_num = 1
        self.start_frame_num = 1
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device.upper()} ✨")

        # Manual correction attributes
        self.manual_mode_var = tk.BooleanVar(value=False)
        self.results_tree = None
        self.selected_tree_item = None

        self.yolo_model = YOLO("yolov8n.pt")
        self.create_widgets()
        self.discover_trackers()

    def create_widgets(self):
        self.top_control_frame = tk.Frame(self.root)
        self.top_control_frame.pack(fill=tk.X, padx=10, pady=5)
        self.btn_select_video = tk.Button(
            self.top_control_frame, text="1. Select Video", command=self.select_video
        )
        self.btn_select_video.pack(side=tk.LEFT, padx=5)
        self.btn_start_tracking = tk.Button(
            self.top_control_frame,
            text="2. Start Tracking",
            state=tk.DISABLED,
            command=self.start_tracking_thread,
        )
        self.btn_start_tracking.pack(side=tk.LEFT, padx=5)
        self.btn_preview = tk.Button(
            self.top_control_frame,
            text="3. Preview",
            state=tk.DISABLED,
            command=self.preview_video,
        )
        self.btn_preview.pack(side=tk.LEFT, padx=5)
        self.btn_save = tk.Button(
            self.top_control_frame,
            text="4. Save",
            state=tk.DISABLED,
            command=self.save_results,
        )
        self.btn_save.pack(side=tk.LEFT, padx=5)
        self.btn_redo = tk.Button(
            self.top_control_frame,
            text="Reset ROI",
            state=tk.DISABLED,
            command=self.reset_for_redo,
        )
        self.btn_redo.pack(side=tk.LEFT, padx=5)
        self.paned_window = tk.PanedWindow(
            self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED
        )
        self.paned_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.left_pane = tk.Frame(self.paned_window)
        self.paned_window.add(self.left_pane, width=800)
        self.canvas = tk.Canvas(self.left_pane, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)
        self.frame_nav_frame = tk.Frame(self.left_pane)
        self.frame_nav_frame.pack(fill=tk.X, pady=5)
        self.btn_prev_frame = tk.Button(
            self.frame_nav_frame,
            text="<",
            command=self._go_to_prev_frame,
            state=tk.DISABLED,
        )
        self.btn_prev_frame.pack(side=tk.LEFT)
        self.frame_slider_var = tk.DoubleVar()
        self.frame_slider = ttk.Scale(
            self.frame_nav_frame,
            from_=1,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.frame_slider_var,
            command=self._on_frame_slider_change,
        )
        self.frame_slider.set(1)
        self.frame_slider.state(["disabled"])
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_next_frame = tk.Button(
            self.frame_nav_frame,
            text=">",
            command=self._go_to_next_frame,
            state=tk.DISABLED,
        )
        self.btn_next_frame.pack(side=tk.LEFT)
        self.frame_label_var = tk.StringVar(value="Frame: 0 / 0")
        self.frame_label = tk.Label(
            self.frame_nav_frame, textvariable=self.frame_label_var, width=15
        )
        self.frame_label.pack(side=tk.LEFT, padx=5)
        self.status_label = tk.Label(
            self.left_pane,
            text="Please select a video file.",
            bd=1,
            relief=tk.SUNKEN,
            anchor=tk.W,
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        # --- Right Pane Setup ---
        self.right_pane = tk.Frame(self.paned_window, bd=2, relief=tk.GROOVE)
        self.paned_window.add(self.right_pane)
        self.paned_window.sash_place(0, 800, 0)
        
        right_container = tk.Frame(self.right_pane)
        right_container.pack(fill=tk.BOTH, expand=True)

        # --- Tracking Options ---
        options_container = tk.LabelFrame(
            right_container, text="Tracking Options", padx=10, pady=10
        )
        options_container.pack(fill=tk.X, padx=10, pady=5, anchor=tk.N)
        
        tk.Label(options_container, text="Tracker Logic:").pack(anchor=tk.W)
        self.tracker_logic_var = tk.StringVar()
        self.tracker_logic_combo = ttk.Combobox(
            options_container, textvariable=self.tracker_logic_var, state="readonly"
        )
        self.tracker_logic_combo.pack(fill=tk.X, pady=(0, 15))
        self.conf_var = tk.DoubleVar(value=0.25)
        tk.Label(options_container, text="Confidence Threshold:").pack(anchor=tk.W)
        self.conf_scale = tk.Scale(
            options_container,
            from_=0.0,
            to=1.0,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.conf_var,
        )
        self.conf_scale.pack(fill=tk.X, pady=(0, 10))
        self.tracker_var = tk.StringVar(value="botsort.yaml")
        tk.Label(options_container, text="Tracker Type (for YOLO):").pack(anchor=tk.W)
        self.tracker_combo = ttk.Combobox(
            options_container,
            textvariable=self.tracker_var,
            values=["botsort.yaml", "bytetrack.yaml"]
        )
        self.tracker_combo.pack(fill=tk.X, pady=(0, 15))
        display_options_frame = tk.LabelFrame(
            options_container, text="Display Options", padx=10, pady=10
        )
        display_options_frame.pack(fill=tk.X, pady=5)
        self.show_bbox_var = tk.BooleanVar(value=True)
        self.show_trail_var = tk.BooleanVar(value=True)
        self.trail_length_var = tk.IntVar(value=100)
        self.show_bbox_check = ttk.Checkbutton(
            display_options_frame, text="Show Bounding Box", variable=self.show_bbox_var
        )
        self.show_bbox_check.pack(anchor=tk.W)
        self.show_trail_check = ttk.Checkbutton(
            display_options_frame,
            text="Show Tracking Trail",
            variable=self.show_trail_var,
        )
        self.show_trail_check.pack(anchor=tk.W)
        tk.Label(display_options_frame, text="Trail Length (frames):").pack(
            anchor=tk.W, pady=(5, 0)
        )
        self.trail_length_scale = tk.Scale(
            display_options_frame,
            from_=0,
            to=500,
            resolution=10,
            orient=tk.HORIZONTAL,
            variable=self.trail_length_var,
        )
        self.trail_length_scale.pack(fill=tk.X)

        # --- Results View ---
        results_container = tk.LabelFrame(
            right_container, text="Tracking Results", padx=10, pady=10
        )
        results_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.manual_mode_check = ttk.Checkbutton(
            results_container,
            text="Enable Manual Correction",
            variable=self.manual_mode_var,
            command=self._on_manual_mode_toggle
        )
        self.manual_mode_check.pack(anchor=tk.W)

        checkpoint_frame = ttk.Frame(results_container)
        checkpoint_frame.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(checkpoint_frame, text="Checkpoint:").pack(side=tk.LEFT, padx=(0, 5))
        self.checkpoint_var = tk.StringVar()
        self.checkpoint_entry = ttk.Entry(checkpoint_frame, textvariable=self.checkpoint_var, width=5)
        self.checkpoint_entry.pack(side=tk.LEFT, padx=5)
        self.btn_set_checkpoint = ttk.Button(checkpoint_frame, text="Set", command=self._set_checkpoint, width=5)
        self.btn_set_checkpoint.pack(side=tk.LEFT, padx=5)

        self.btn_delete_data = ttk.Button(checkpoint_frame, text="Delete", command=self._delete_frame_data, width=7)
        self.btn_delete_data.pack(side=tk.LEFT, padx=5)

        self._create_results_tree(results_container)

        self.ix, self.iy = -1, -1
        self.root.bind("<KeyPress-Left>", self._on_key_left)
        self.root.bind("<KeyPress-Right>", self._on_key_right)

    def _create_results_tree(self, parent):
        tree_frame = tk.Frame(parent)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.results_tree = ttk.Treeview(
            tree_frame,
            columns=("Frame", "X", "Y", "W", "H", "CP"),
            show="headings",
            selectmode="browse"
        )
        self.results_tree.heading("Frame", text="Frame")
        self.results_tree.heading("X", text="X")
        self.results_tree.heading("Y", text="Y")
        self.results_tree.heading("W", text="W")
        self.results_tree.heading("H", text="H")
        self.results_tree.heading("CP", text="CP")
        self.results_tree.column("Frame", width=60, anchor=tk.CENTER)
        self.results_tree.column("X", width=70, anchor=tk.E)
        self.results_tree.column("Y", width=70, anchor=tk.E)
        self.results_tree.column("W", width=50, anchor=tk.E)
        self.results_tree.column("H", width=50, anchor=tk.E)
        self.results_tree.column("CP", width=40, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.results_tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.results_tree.xview)
        self.results_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        self.results_tree.pack(fill=tk.BOTH, expand=True)

        self.results_tree.tag_configure("missing", foreground="red")
        self.results_tree.tag_configure("manual", foreground="blue")
        self.results_tree.bind("<<TreeviewSelect>>", self._on_result_select)

    def _on_manual_mode_toggle(self):
        if self.manual_mode_var.get():
            self.status_label.config(text="Manual Correction Enabled. Select a frame and click on the image to correct.")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")
        else:
            self.status_label.config(text="Manual Correction Disabled. Draw a box to define a new ROI.")
            self.canvas.bind("<B1-Motion>", self.on_mouse_move)
            self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)

    def discover_trackers(self):
        tracker_dir = "trackers"
        if not os.path.isdir(tracker_dir):
            return
        files = [
            f.replace(".py", "")
            for f in os.listdir(tracker_dir)
            if f.endswith(".py")
            and not f.startswith("__")
            and not f.startswith("base_")
        ]
        if files:
            files.insert(0, 'YOLOv8_tracker')
            self.tracker_logic_combo["values"] = files
            self.tracker_logic_var.set(files[0])

    def start_tracking_thread(self):
        if not self.roi:
            messagebox.showwarning("Warning", "No tracking target has been selected.")
            return

        if self.track_history and "yolo" in self.tracker_logic_var.get().lower():
            self.yolo_model = YOLO("yolov8n.pt")
            print("YOLO model has been reset for re-tracking.")

        self.is_tracking = True
        self.btn_start_tracking.config(state=tk.DISABLED)
        self.btn_select_video.config(state=tk.DISABLED)
        self.btn_redo.config(state=tk.DISABLED)
        self.frame_slider.state(["disabled"])
        self.btn_prev_frame.config(state=tk.DISABLED)
        self.btn_next_frame.config(state=tk.DISABLED)
        self.status_label.config(text=f"Tracking from frame {self.start_frame_num}...")
        self.progress = ttk.Progressbar(
            self.left_pane, orient="horizontal", mode="determinate"
        )
        self.progress.pack(fill=tk.X, side=tk.BOTTOM)
        thread = threading.Thread(target=self.run_dynamic_tracker, daemon=True)
        thread.start()

    def _run_yolo_tracker_logic(self):
        conf = self.conf_var.get()
        tracker_type = self.tracker_var.get()
        
        new_tracked_data = {}
        tracked_id = None

        results_generator = self.yolo_model.track(
            source=self.video_path,
            stream=True,
            persist=True,
            device=self.device,
            verbose=False,
            conf=conf,
            tracker=tracker_type,
        )

        frame_number = 0
        self.progress.config(maximum=self.total_frames)
        
        for results in results_generator:
            frame_number += 1
            self.root.after_idle(lambda v=frame_number: self.progress.config(value=v))

            if frame_number < self.start_frame_num:
                continue

            if tracked_id is None:
                if results.boxes.id is not None:
                    boxes, ids, confs = (
                        results.boxes.xywh.cpu(),
                        results.boxes.id,
                        results.boxes.conf.cpu(),
                    )
                    best_iou = 0
                    for i, box in enumerate(boxes):
                        if confs[i] < conf:
                            continue
                        x, y, w, h = box.tolist()
                        det_box = (int(x - w / 2), int(y - h / 2), int(w), int(h))
                        roi_x1, roi_y1, roi_w, roi_h = self.roi
                        inter_x1, inter_y1 = max(roi_x1, det_box[0]), max(roi_y1, det_box[1])
                        inter_x2, inter_y2 = min(roi_x1 + roi_w, det_box[0] + det_box[2]), min(roi_y1 + roi_h, det_box[1] + det_box[3])
                        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                        union_area = (roi_w * roi_h) + (det_box[2] * det_box[3]) - inter_area
                        iou = inter_area / union_area if union_area > 0 else 0
                        if iou > best_iou:
                            best_iou, tracked_id = iou, int(ids[i])

            if tracked_id is not None and results.boxes.id is not None:
                for i, box in enumerate(results.boxes.xywh.cpu()):
                    if int(results.boxes.id[i]) == tracked_id:
                        x, y, w, h = box.tolist()
                        new_tracked_data[frame_number] = [frame_number, x, y, w, h, 0]
                        break
        
        # Start with a copy of the old history, or a full list of empty placeholders
        if self.track_history:
            merged_history = [list(rec) for rec in self.track_history]
        else:
            merged_history = [[i, None, None, None, None, 0] for i in range(1, self.total_frames + 1)]

        # Overwrite the history from the start frame of the new tracking run
        for i in range(self.start_frame_num, self.total_frames + 1):
            list_index = i - 1
            if list_index < len(merged_history):
                if i in new_tracked_data:
                    merged_history[list_index] = new_tracked_data[i]
                else:
                    # If the new run didn't find the object, clear the data and reset checkpoint
                    merged_history[list_index] = [i, None, None, None, None, 0]
        
        return merged_history

    def run_dynamic_tracker(self):
        tracker_name = self.tracker_logic_var.get()
        new_history_for_ui = None
        try:
            if "yolo" in tracker_name.lower():
                self.track_history = self._run_yolo_tracker_logic()
            else:
                history_to_keep = self.track_history[:self.start_frame_num - 1] if self.track_history else []
                
                module_name = f"trackers.{tracker_name}"
                tracker_module = importlib.import_module(module_name)
                TrackerClass = next(
                    (
                        obj for name, obj in inspect.getmembers(tracker_module)
                        if inspect.isclass(obj) and name != "BaseTracker" and hasattr(obj, "track")
                    ),
                    None,
                )
                if not TrackerClass:
                    raise ImportError(f"Could not find a valid tracker class in {tracker_name}.py")

                tracker_instance = TrackerClass()
                options = {"device": self.device, "total_frames": self.total_frames}

                self.progress.config(maximum=self.total_frames)
                self.progress.config(value=self.start_frame_num - 1)

                def progress_callback(processed_count):
                    abs_frame = self.start_frame_num + processed_count - 1
                    self.root.after_idle(lambda v=abs_frame: self.progress.config(value=v))

                partial_history = tracker_instance.track(
                    video_path=self.video_path,
                    start_frame=self.start_frame_num,
                    roi=self.roi,
                    options=options,
                    progress_callback=progress_callback,
                )

                tracked_data = {item[0]: item[1:] for item in partial_history}
                
                new_run_segment = []
                for i in range(self.start_frame_num, self.total_frames + 1):
                    if i in tracked_data:
                        new_run_segment.append([i] + tracked_data[i] + [0])
                    else:
                        new_run_segment.append([i, None, None, None, None, 0])
                
                self.track_history = history_to_keep + new_run_segment
            
            new_history_for_ui = self.track_history.copy()

        except Exception as e:
            self.root.after_idle(
                lambda err=e: messagebox.showerror("Tracking Error", f"An error occurred in {tracker_name}:\n{err}")
            )
            self.track_history = []
            new_history_for_ui = []
        finally:
            self.root.after_idle(lambda: self.on_tracking_complete(new_history_for_ui))

    def _on_canvas_press(self, event):
        if self.manual_mode_var.get():
            self._handle_manual_correction_click(event)
        else:
            if self.current_frame_pil and not self.is_tracking:
                self.ix, self.iy = event.x, event.y

    def _handle_manual_correction_click(self, event):
        if not self.selected_tree_item:
            self.status_label.config(text="Select a frame from the results list first.")
            return
        if not self.current_frame_pil:
            return

        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        img_w, img_h = self.resized_pil_image.size
        x_offset = (canvas_w - img_w) // 2
        y_offset = (canvas_h - img_h) // 2
        scale = self.current_frame_pil.width / img_w
        img_x = (event.x - x_offset) * scale
        img_y = (event.y - y_offset) * scale

        item_values = self.results_tree.item(self.selected_tree_item, "values")
        frame_num = int(item_values[0])

        found = False
        for i, record in enumerate(self.track_history):
            if record[0] == frame_num:
                roi_w = self.roi[2] if self.roi else 10
                roi_h = self.roi[3] if self.roi else 10
                existing_cp = record[5]
                self.track_history[i] = [frame_num, img_x, img_y, roi_w, roi_h, existing_cp]
                found = True
                break
        
        if not found:
            self.status_label.config(text=f"Error: Frame {frame_num} not in history.")
            return

        self.results_tree.item(self.selected_tree_item,
                               values=(frame_num, f"{img_x:.2f}", f"{img_y:.2f}", self.track_history[i][3], self.track_history[i][4], self.track_history[i][5]),
                               tags=("manual",))
        self.status_label.config(text=f"Updated coordinates for frame {frame_num}.")
        self._update_frame_display(frame_num)

    def _set_checkpoint(self):
        if not self.selected_tree_item:
            messagebox.showwarning("Warning", "No frame selected in the results list.")
            return

        try:
            new_cp_value = int(self.checkpoint_var.get())
        except (ValueError, TypeError):
            messagebox.showwarning("Warning", "Please enter a valid integer for the checkpoint.")
            return

        item_values = list(self.results_tree.item(self.selected_tree_item, "values"))
        frame_num = int(item_values[0])

        for i, record in enumerate(self.track_history):
            if record[0] == frame_num:
                self.track_history[i][5] = new_cp_value
                break
        
        item_values[5] = new_cp_value
        self.results_tree.item(self.selected_tree_item, values=tuple(item_values))
        self.status_label.config(text=f"Set checkpoint for frame {frame_num} to {new_cp_value}.")

    def _delete_frame_data(self):
        if not self.selected_tree_item:
            messagebox.showwarning("Warning", "No frame selected in the results list.")
            return

        item_values = list(self.results_tree.item(self.selected_tree_item, "values"))
        frame_num = int(item_values[0])

        found = False
        for i, record in enumerate(self.track_history):
            if record[0] == frame_num:
                self.track_history[i] = [frame_num, None, None, None, None, record[5]]
                found = True
                break
        
        if not found:
            self.status_label.config(text=f"Error: Frame {frame_num} not in history.")
            return

        new_values = (frame_num, "", "", "", "", self.track_history[i][5])
        self.results_tree.item(self.selected_tree_item, values=new_values, tags=("missing",))
        
        self.status_label.config(text=f"Deleted tracking data for frame {frame_num}.")
        self._update_frame_display(frame_num)

    def on_mouse_release(self, event):
        if self.ix != -1 and self.current_frame_pil and not self.is_tracking:
            self.start_frame_num = self.current_frame_num
            canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
            img_w, img_h = self.resized_pil_image.size
            x_offset = (canvas_w - img_w) // 2
            y_offset = (canvas_h - img_h) // 2
            scale = self.current_frame_pil.width / img_w
            x1 = (self.ix - x_offset) * scale
            y1 = (self.iy - y_offset) * scale
            x2 = (event.x - x_offset) * scale
            y2 = (event.y - y_offset) * scale
            roi_x, roi_y = int(min(x1, x2)), int(min(y1, y2))
            roi_w, roi_h = int(abs(x1 - x2)), int(abs(y1 - y2))
            
            MIN_ROI_SIZE = 5 
            if roi_w < MIN_ROI_SIZE or roi_h < MIN_ROI_SIZE:
                self.ix = -1
                self.display_image(self.current_frame_pil)
                self.status_label.config(text="Target box is too small. Please draw a larger box.")
                return

            self.roi = (roi_x, roi_y, roi_w, roi_h)
            self.btn_start_tracking.config(state=tk.NORMAL)
            self.btn_redo.config(state=tk.NORMAL)
            self.status_label.config(
                text=f"Target selected at frame {self.start_frame_num}. Press 'Start Tracking'."
            )
            self.ix = -1

    def select_video(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            initialdir="data",
            filetypes=[("Video files", "*.mp4 *.MP4 *.mov *.MOV *.avi *.AVI"), ("All files", "*.*")],
        )
        if not path:
            return
        self.video_path = path
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Failed to load the video file.")
            self.cap = None
            return
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_slider.config(to=self.total_frames)
        self.frame_slider.state(["!disabled"])
        self.btn_prev_frame.config(state=tk.NORMAL)
        self.btn_next_frame.config(state=tk.NORMAL)
        self.reset_for_redo()
        self._update_frame_display(1)
        self.status_label.config(
            text=f"Video: {os.path.basename(self.video_path)} | Use slider or buttons to find a frame, then draw a box."
        )

    def _update_frame_display(self, frame_num):
        if not self.cap or self.is_tracking:
            return
        frame_num = int(frame_num)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num - 1)
        ret, frame = self.cap.read()
        if not ret:
            return
        self.current_frame_num = frame_num
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.current_frame_pil = Image.fromarray(frame_rgb)

        pil_image_to_display = self.current_frame_pil.copy()
        frame_data = None
        for record in self.track_history:
            if record[0] == self.current_frame_num and record[1] is not None:
                frame_data = record
                break
        
        if frame_data:
            draw = ImageDraw.Draw(pil_image_to_display)
            _, x, y, w, h, _ = frame_data
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            
            is_manual = False
            if self.results_tree:
                for item_id in self.results_tree.get_children():
                    item_values = self.results_tree.item(item_id, "values")
                    if item_values and len(item_values) > 0 and int(item_values[0]) == self.current_frame_num:
                        if "manual" in self.results_tree.item(item_id, "tags"):
                            is_manual = True
                        break
            
            outline_color = "blue" if is_manual else "green"
            draw.rectangle([x1, y1, x2, y2], outline=outline_color, width=2)
            draw.line([x - 5, y, x + 5, y], fill=outline_color, width=1)
            draw.line([x, y - 5, x, y + 5], fill=outline_color, width=1)

        self.display_image(pil_image_to_display)
        self.frame_slider_var.set(frame_num)
        self.frame_label_var.set(f"Frame: {frame_num} / {self.total_frames}")

    def _on_result_select(self, event):
        selection = self.results_tree.selection()
        if not selection:
            self.selected_tree_item = None
            return
        self.selected_tree_item = selection[0]
        item_values = self.results_tree.item(self.selected_tree_item, "values")
        frame_num = int(item_values[0])
        self._update_frame_display(frame_num)

    def _populate_results_tree(self, history_to_populate):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        if not history_to_populate:
            return
        for record in history_to_populate:
            frame_num, x, y, w, h, cp = record
            if x is None:
                values = (frame_num, "", "", "", "", cp)
                tags = ("missing",)
            else:
                values = (frame_num, f"{x:.2f}", f"{y:.2f}", f"{w:.2f}", f"{h:.2f}", cp)
                tags = ()
            self.results_tree.insert("", tk.END, values=values, tags=tags)

    def _on_frame_slider_change(self, val):
        self._update_frame_display(float(val))

    def _go_to_prev_frame(self):
        if self.current_frame_num > 1:
            self._update_frame_display(self.current_frame_num - 1)

    def _go_to_next_frame(self):
        if self.current_frame_num < self.total_frames:
            self._update_frame_display(self.current_frame_num + 1)

    def _on_key_left(self, event):
        if not self.is_tracking and self.cap:
            self._go_to_prev_frame()

    def _on_key_right(self, event):
        if not self.is_tracking and self.cap:
            self._go_to_next_frame()

    def display_image(self, pil_image):
        self.root.update_idletasks()
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            canvas_w, canvas_h = 800, 600
        img_w, img_h = pil_image.size
        ratio = min(canvas_w / img_w, canvas_h / img_h)
        new_size = (int(img_w * ratio), int(img_h * ratio))
        self.resized_pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(self.resized_pil_image)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_w // 2, canvas_h // 2, anchor=tk.CENTER, image=self.tk_image
        )

    def on_mouse_press(self, event):
        if self.current_frame_pil and not self.is_tracking:
            self.ix, self.iy = event.x, event.y

    def on_mouse_move(self, event):
        if self.ix != -1 and self.current_frame_pil and not self.is_tracking:
            self.display_image(self.current_frame_pil)
            self.canvas.create_rectangle(
                self.ix, self.iy, event.x, event.y, outline="green", width=2
            )

    def on_tracking_complete(self, final_history):
        self.is_tracking = False
        self.progress.pack_forget()
        self.btn_preview.config(state=tk.NORMAL)
        self.btn_save.config(state=tk.NORMAL)
        self.btn_redo.config(state=tk.NORMAL)
        self.btn_select_video.config(state=tk.NORMAL)
        self.frame_slider.state(["!disabled"])
        self.btn_prev_frame.config(state=tk.NORMAL)
        self.btn_next_frame.config(state=tk.NORMAL)
        self.status_label.config(text="Tracking complete. Preview, Save, or Reset.")
        self._populate_results_tree(final_history)

    def draw_tracking_results(self, frame, frame_number, history_df, trail_points):
            frame = frame.copy()
            point_added = False
            try:
                data = history_df.loc[frame_number] 
                if pd.notna(data.x):
                    x, y, w, h = float(data.x), float(data.y), float(data.w), float(data.h)
                    center_point = (int(x), int(y))
                    trail_points.append(center_point)
                    point_added = True
                    if self.show_bbox_var.get():
                        x1, y1, x2, y2 = int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            except KeyError:
                pass
            except Exception as e:
                print(f"!!! PYTHON ERROR in draw_tracking (Frame {frame_number}): {e}", flush=True)

            if not point_added:
                trail_points.append(None)

            if self.show_trail_var.get() and len(trail_points) > 1:
                num_points = len(trail_points)
                for i in range(1, num_points):
                    if trail_points[i - 1] is None or trail_points[i] is None:
                        continue
                    hue = int(120 * (i / (num_points - 1))) if num_points > 1 else 0
                    color_hsv = np.uint8([[[hue, 255, 255]]])
                    color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
                    cv2.line(frame, trail_points[i - 1], trail_points[i], tuple(color_bgr.tolist()), 2)
            return frame

    def preview_video(self):
            if not self.track_history:
                messagebox.showinfo("Info", "No tracking data to preview.")
                return
            
            cap = cv2.VideoCapture(self.video_path)
            history_df = pd.DataFrame(
                self.track_history, columns=["frame", "x", "y", "w", "h", "checkpoint"]
            ).set_index("frame")
            
            window_name = "Preview"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            trail_length = self.trail_length_var.get()
            trail_points = deque(maxlen=trail_length if trail_length > 0 else None)
            
            while cap.isOpened():
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    trail_points.clear()
                    continue
                
                frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                frame = self.draw_tracking_results(
                    frame, frame_number, history_df, trail_points
                )
                cv2.imshow(window_name, frame)

                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break
            
            cap.release()
            cv2.destroyAllWindows()

    def save_results(self):
        if not self.track_history:
            messagebox.showerror("Error", "No data to save.")
            return
        
        initial_dir = None
        initial_file = None
        if self.video_path:
            video_dir = os.path.dirname(self.video_path)
            video_filename_without_ext = os.path.splitext(os.path.basename(self.video_path))[0]
            initial_dir = video_dir
            initial_file = f"{video_filename_without_ext}.csv"

        base_path = filedialog.asksaveasfilename(
            title="Specify file name to save (no extension)",
            initialdir=initial_dir,
            initialfile=initial_file,
            defaultextension=".csv",
            filetypes=[("CSV file", "*.csv")],
        )
        if not base_path:
            return
        base_name, _ = os.path.splitext(base_path)
        csv_path = base_name + ".csv"
        video_path = base_name + "_preview.mp4"
        
        # Full DataFrame for video preview
        full_df = pd.DataFrame(self.track_history, columns=["frame", "x", "y", "w", "h", "checkpoint"])
        
        # Filtered DataFrame for CSV saving
        csv_df = full_df[["frame", "x", "y", "checkpoint"]]
        csv_df.to_csv(csv_path, index=False)

        self.status_label.config(text=f"Saving preview video... {os.path.basename(video_path)}")
        thread = threading.Thread(
            target=self.write_video_file, args=(video_path, full_df, csv_path), daemon=True
        )
        thread.start()

    def write_video_file(self, output_path, history_df, csv_path):
        cap = cv2.VideoCapture(self.video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        history_df = history_df.set_index("frame")
        trail_length = self.trail_length_var.get()
        trail_points = deque(maxlen=trail_length if trail_length > 0 else None)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for frame_number in range(1, total_frames + 1):
            ret, frame = cap.read()
            if not ret:
                continue
            frame = self.draw_tracking_results(
                frame, frame_number, history_df, trail_points
            )
            out.write(frame)
        cap.release()
        out.release()
        self.root.after_idle(
            lambda:
                messagebox.showinfo(
                    "Complete",
                    f"Save complete.\nCSV: {os.path.basename(csv_path)}\nVideo: {os.path.basename(output_path)}",
                )
        )
        self.root.after_idle(lambda: self.status_label.config(text="Save complete."))

    def reset_for_redo(self):
        self.track_history = []
        self.roi = None
        self.btn_start_tracking.config(state=tk.DISABLED)
        self.btn_preview.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)
        self.btn_redo.config(state=tk.DISABLED)
        
        if self.results_tree:
            self._populate_results_tree(self.track_history)

        if self.current_frame_pil:
            self._update_frame_display(self.current_frame_num)
            self.status_label.config(
                text="Reset. Please draw a new box around the target."
            )

# --- アプリケーションのエントリーポイント ---
if __name__ == "__main__":
    try:
        if root and root.winfo_exists():
            root.destroy()
    except (NameError, tk.TclError):
        pass

    root = tk.Tk()
    app = VideoTrackerApp(root)
    root.mainloop()
