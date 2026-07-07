import cv2
import numpy as np
import os
from config import ConfigModel
from utilities.image_processing import (
    stack_label_above_image,
    apply_cmap,
    color_map_from_txt,
    normalize_array,
    trim_outliers,
)
from utilities.reconstruction import Reconstruction3D
from utilities.visualization import Visualize3D
from utilities.gelsightmini import GelSightMini
from utilities.logger import log_message
from utilities.data_recorder import (
    MetadataLogger,
    new_sample_id,
    save_depth_data,
    save_rgb_image,
)


def UpdateView(
    image: np.ndarray,
    cam_stream: GelSightMini,
    reconstruction: Reconstruction3D,
    visualizer3D: Visualize3D,
    cmap: np.ndarray,
    config: ConfigModel,
    window_title: str,
) -> tuple[np.ndarray, np.ndarray]:

    # Compute depth map and gradients.
    depth_map, contact_mask, grad_x, grad_y = reconstruction.get_depthmap(
        image=image,
        markers_threshold=(config.marker_mask_min, config.marker_mask_max),
    )

    if visualizer3D:
        visualizer3D.update(depth_map, gradient_x=grad_x, gradient_y=grad_y)

    if np.isnan(depth_map).any():
        return

    depth_map_trimmed = trim_outliers(depth_map, 1, 99)
    depth_map_normalized = normalize_array(array=depth_map_trimmed, min_divider=10)
    depth_rgb = apply_cmap(data=depth_map_normalized, cmap=cmap)

    # Convert masks to 8-bit grayscale.
    contact_mask = (contact_mask * 255).astype(np.uint8)

    # Convert grayscale images to 3-channel for stacking.
    contact_mask_rgb = cv2.cvtColor(contact_mask, cv2.COLOR_GRAY2BGR)

    # Apply labels above images
    frame_labeled = stack_label_above_image(
        image, f"Camera Feed {int(cam_stream.fps)} FPS", 30
    )

    depth_labeled = stack_label_above_image(depth_rgb, "Depth", 30)
    contact_mask_labeled = stack_label_above_image(contact_mask_rgb, "Contact Mask", 30)
    # Increase spacing between images by adding black spacers
    spacing_size = 30
    horizontal_spacer = np.zeros(
        (frame_labeled.shape[0], spacing_size, 3), dtype=np.uint8
    )

    top_row = np.hstack(
        (
            frame_labeled,
            horizontal_spacer,
            contact_mask_labeled,
            horizontal_spacer,
            depth_labeled,
        )
    )

    display_frame = top_row

    # Scale the display frame
    display_frame = cv2.resize(
        display_frame,
        (
            int(display_frame.shape[1] * config.cv_image_stack_scale),
            int(display_frame.shape[0] * config.cv_image_stack_scale),
        ),
        interpolation=cv2.INTER_NEAREST,
    )
    display_frame = display_frame.astype(np.uint8)

    # Show the combined image.
    cv2.imshow(window_title, display_frame)
    return depth_map, depth_rgb


def choose_output_folder(initial_folder: str = None) -> str:
    """Show a native folder chooser and return Desktop when it is cancelled."""
    initial_folder = initial_folder or os.path.join(os.path.expanduser("~"), "Desktop")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            title="Select GelSight data folder", initialdir=initial_folder
        )
        root.destroy()
        return selected or initial_folder
    except Exception as error:
        log_message(f"Folder chooser unavailable, using {initial_folder}: {error}")
        return initial_folder


class CaptureControlPanel:
    """Small native control window for 3D capture actions."""

    def __init__(self, folder: str):
        import tkinter as tk
        from tkinter import filedialog

        self.tk = tk
        self.filedialog = filedialog
        self.folder = folder
        self.action = None
        self.closed = False
        self.root = tk.Tk()
        self.root.title("GelSight 3D Capture")
        self.root.attributes("-topmost", True)
        self.folder_var = tk.StringVar(value=folder)
        self.status_var = tk.StringVar(value="Ready")

        tk.Label(self.root, textvariable=self.folder_var, anchor="w", width=70).pack(
            padx=10, pady=(10, 4)
        )
        controls = tk.Frame(self.root)
        controls.pack(padx=10, pady=4)
        tk.Button(controls, text="Choose Folder", command=self.choose_folder).pack(
            side="left", padx=4
        )
        tk.Button(controls, text="Start Recording", command=self.start).pack(
            side="left", padx=4
        )
        tk.Button(controls, text="Stop Recording", command=self.stop).pack(
            side="left", padx=4
        )
        tk.Button(controls, text="Save Image", command=self.save).pack(
            side="left", padx=4
        )
        tk.Label(self.root, textvariable=self.status_var).pack(padx=10, pady=(4, 10))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def choose_folder(self):
        selected = self.filedialog.askdirectory(
            title="Select GelSight 3D data folder",
            initialdir=self.folder,
            mustexist=True,
        )
        if selected:
            self.folder = selected
            self.folder_var.set(selected)
            self.action = "folder"

    def start(self):
        self.action = "start"

    def stop(self):
        self.action = "stop"

    def save(self):
        self.action = "save"

    def set_status(self, text: str):
        self.status_var.set(text)

    def close(self):
        self.closed = True
        self.action = "quit"

    def poll(self):
        if self.closed:
            return "quit"
        try:
            self.root.update_idletasks()
            self.root.update()
        except self.tk.TclError:
            return "quit"
        action = self.action
        self.action = None
        return action

    def destroy(self):
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass


def View3D(config: ConfigModel, output_folder: str = None):
    WINDOW_TITLE = "Multi-View (Camera, Contact, Depth)"
    output_folder = output_folder or choose_output_folder()
    os.makedirs(output_folder, exist_ok=True)
    metadata_logger = MetadataLogger(output_folder, "demo_view3D")
    control_panel = CaptureControlPanel(output_folder)
    log_message(f"Saving captures to: {output_folder}")
    log_message("Controls: s=save depth sample, r=start/stop video, q=quit")

    reconstruction = Reconstruction3D(
        image_width=config.camera_width,
        image_height=config.camera_height,
        use_gpu=config.use_gpu,  # Change to True if you want to use CUDA.
    )

    # Load the trained network using the existing method in reconstruction.py.
    if reconstruction.load_nn(config.nn_model_path) is None:
        log_message("Failed to load model. Exiting.")
        return

    if config.pointcloud_enabled:
        # Initialize the 3D Visualizer.
        visualizer3D = Visualize3D(
            pointcloud_size_x=config.camera_width,
            pointcloud_size_y=config.camera_height,
            save_path="",  # Provide a path if you want to save point clouds.
            window_width=int(config.pointcloud_window_scale * config.camera_width),
            window_height=int(config.pointcloud_window_scale * config.camera_height),
        )
    else:
        visualizer3D = None

    cmap = color_map_from_txt(
        path=config.cmap_txt_path, is_bgr=config.cmap_in_BGR_format
    )

    # Initialize the camera stream.
    cam_stream = GelSightMini(
        target_width=config.camera_width, target_height=config.camera_height
    )
    devices = cam_stream.get_device_list()
    log_message(f"Available camera devices: {devices}")
    # For testing, select device index 0 (adjust if needed).
    cam_stream.select_device(config.default_camera_index)
    cam_stream.start()
    video_writer = None
    video_path = None
    video_sample_id = None
    video_start_frame = 0
    latest_capture_rgb = None
    latest_depth_map = None
    latest_depth_rgb = None

    def save_sample(sample_id: str, mode: str, saved_video_path: str = ""):
        if latest_capture_rgb is None or latest_depth_map is None:
            log_message("No frame available to save yet.")
            return
        image_path = save_rgb_image(
            latest_capture_rgb, output_folder, f"{sample_id}_image.png"
        )
        depth_image_path, depth_npy_path = save_depth_data(
            latest_depth_map, latest_depth_rgb, output_folder, sample_id
        )
        metadata_logger.log(
            mode,
            sample_id=sample_id,
            image_path=image_path,
            video_path=saved_video_path,
            depth_image_path=depth_image_path,
            depth_npy_path=depth_npy_path,
            camera_device=cam_stream.camera.device if cam_stream.camera else "",
            width=config.camera_width,
            height=config.camera_height,
            fps=f"{cam_stream.fps:.3f}",
            frame_count=(
                max(0, cam_stream.frame_count - video_start_frame)
                if saved_video_path
                else 1
            ),
            notes="Depth values are stored as a float NumPy array; PNG is colorized.",
        )
        log_message(f"Saved sample: {sample_id}")

    # Main loop: capture frames, compute depth map, and update the 3D view.
    try:
        while True:
            # Get a new frame from the camera.
            frame = cam_stream.update(dt=0)
            if frame is None:
                continue
            latest_capture_rgb = frame.copy()

            if video_writer is not None:
                video_writer.write(cv2.cvtColor(latest_capture_rgb, cv2.COLOR_RGB2BGR))

            # Convert color
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            latest_depth_map, latest_depth_rgb = UpdateView(
                image=frame,
                cam_stream=cam_stream,
                reconstruction=reconstruction,
                visualizer3D=visualizer3D,
                cmap=cmap,
                config=config,
                window_title=WINDOW_TITLE,
            )

            # Exit conditions.
            # When press 'q' on keyboard
            key = cv2.waitKey(1) & 0xFF
            action = control_panel.poll()
            if action == "folder":
                if video_writer is None:
                    output_folder = control_panel.folder
                    os.makedirs(output_folder, exist_ok=True)
                    metadata_logger.set_folder(output_folder)
                    log_message(f"Saving captures to: {output_folder}")
                else:
                    control_panel.folder = output_folder
                    control_panel.folder_var.set(output_folder)
                    control_panel.set_status("Stop recording before changing folder")

            if key == ord("s") or action == "save":
                save_sample(new_sample_id("depth_image"), "depth_image")
                control_panel.set_status("Image + depth sample saved")
            elif (key == ord("r") and video_writer is None) or action == "start":
                if video_writer is None:
                    video_sample_id = new_sample_id("depth_video")
                    video_path = os.path.join(output_folder, f"{video_sample_id}.mp4")
                    video_start_frame = cam_stream.frame_count
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        cam_stream.fps if cam_stream.fps > 0 else 30,
                        (config.camera_width, config.camera_height),
                    )
                    log_message(f"Started recording: {video_path}")
                    control_panel.set_status("Recording...")
            elif (key == ord("r") and video_writer is not None) or action == "stop":
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    save_sample(video_sample_id, "depth_video", video_path)
                    log_message(f"Stopped recording: {video_path}")
                    control_panel.set_status("Capture package saved")
            elif key == ord("q") or action == "quit":
                break

            # Check if the window has been closed by the user.
            # cv2.getWindowProperty returns a value < 1 when the window is closed.
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                # workaround to better catch widnow exit request
                for _ in range(5):
                    cv2.waitKey(1)
                break

    except KeyboardInterrupt:
        log_message("Exiting...")
    finally:
        # Release the camera and close windows.
        if cam_stream.camera is not None:
            cam_stream.camera.release()
        if video_writer is not None:
            video_writer.release()
            save_sample(video_sample_id, "depth_video", video_path)
        cv2.destroyAllWindows()
        if visualizer3D:
            visualizer3D.visualizer.destroy_window()
        control_panel.destroy()


if __name__ == "__main__":
    import argparse
    from config import GSConfig

    parser = argparse.ArgumentParser(
        description="Run the Gelsight Mini Viewer with an optional config file."
    )
    parser.add_argument(
        "--gs-config",
        type=str,
        default=None,
        help="Path to the JSON configuration file. If not provided, default config is used.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Capture directory. When omitted, a folder chooser is shown.",
    )

    args = parser.parse_args()

    if args.gs_config is not None:
        log_message(f"Provided config path: {args.gs_config}")
    else:
        log_message(f"Didn't provide custom config path.")
        log_message(
            f"Using default config path './default_config.json' if such file exists."
        )
        log_message(
            f"Using default_config variable from 'config.py' if './default_config.json' is not available"
        )
        args.gs_config = "default_config.json"

    gs_config = GSConfig(args.gs_config)
    View3D(config=gs_config.config, output_folder=args.output_dir)
