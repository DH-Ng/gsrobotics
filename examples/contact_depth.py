import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from gelsight.config import ConfigModel
from gelsight.utilities.image_processing import (
    stack_label_above_image,
    apply_cmap,
    color_map_from_txt,
    normalize_array,
    trim_outliers,
    nearest_fill_via_distance_transform
)
from gelsight.utilities.reconstruction import Reconstruction3D
from gelsight.utilities.visualization import Visualize3D
from gelsight.gelsightmini import GelSightMini
from gelsight.utilities.logger import log_message


# contact depth shown as white, `debug_vis_max_depth_mm` of the TacEx contact simulator
CONTACT_MAX_DEPTH_MM = 2.5


def get_contact_depth(
    image: np.ndarray,
    reconstruction: Reconstruction3D,
    window_title: str,
):
    # Compute depth map and gradients.
    depth_map, contact_mask, grad_x, grad_y = reconstruction.get_depthmap(
        image=image,
    )
    # the viewer and the color map expect heights in pixel units
    reconstruction_depth_mm = depth_map / reconstruction.mm_per_pixel

    # contact outputs as in TacEx, shown like its debug visualization
    contact = reconstruction.get_contact_outputs(
        reconstruction_depth_mm, contact_mask,
    )
    # normalize
    depth_map_trimmed = trim_outliers(CONTACT_MAX_DEPTH_MM - reconstruction_depth_mm, 1, 99)
    contact_depth_gray = normalize_array(array= depth_map_trimmed, min_divider=10)

    # contact_depth_gray =  contact["contact_depth"] / CONTACT_MAX_DEPTH_MM
    # contact_depth_gray = np.clip(
    #     contact["contact_depth"] / CONTACT_MAX_DEPTH_MM, 0.0, 1.0
    # )
    # contact_depth_gray = nearest_fill_via_distance_transform(contact_depth_gray, contact["contact_mask"] != 1.0)

    # blur to get rid of fine texture
    contact_depth_gray = cv2.blur(contact_depth_gray, (15, 15))


    # Show the image.
    cv2.imshow(window_title, contact_depth_gray)


def View3D(config: ConfigModel):
    WINDOW_TITLE = "Sensor Contact Depth"

    reconstruction = Reconstruction3D(
        image_width=config.camera_width,
        image_height=config.camera_height,
        use_gpu=config.use_gpu,  # Change to True if you want to use CUDA.
        net_path=config.nn_model_path,
        mm_per_pixel=config.mm_per_pixel,
        marker_gel=config.marker_gel,
    )

    # Initialize the camera stream.
    cam_stream = GelSightMini(
        target_width=config.camera_width, target_height=config.camera_height
    )
    devices = cam_stream.get_device_list()
    log_message(f"Available camera devices: {devices}")
    # For testing, select device index 0 (adjust if needed).
    cam_stream.select_device() 
    cam_stream.start()

    # Main loop: capture frames, compute depth map, and update the 3D view.
    try:
        while True:
            # Get a new frame from the camera.
            frame = cam_stream.update(dt=0)
            if frame is None:
                continue

            # Convert color
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cv2.imshow("Real img", frame)

            # # blur to get rid of fine texture
            # frame = cv2.blur(frame, (25, 25))
            # cv2.imshow("Smoothed img", frame)

            get_contact_depth(
                image=frame,
                reconstruction=reconstruction,
                window_title=WINDOW_TITLE
            )

            # Exit conditions.
            # When press 'q' on keyboard
            if cv2.waitKey(1) & 0xFF == ord("q"):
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
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    from gelsight.config import GSConfig

    parser = argparse.ArgumentParser(
        description="Run the Gelsight Mini Viewer with an optional config file."
    )
    parser.add_argument(
        "--gs-config",
        type=str,
        default=None,
        help="Path to the JSON configuration file. If not provided, default config is used.",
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
    gs_config.config.camera_width = 320
    gs_config.config.camera_height = 240
    View3D(config=gs_config.config)
