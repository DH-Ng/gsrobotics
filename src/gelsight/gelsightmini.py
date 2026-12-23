import os

# Shorten OpenCV's blocking V4L2 reads (default: 10 s). Best effort: this may have
# no effect if cv2 was imported before this module.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "3")

import atexit
import cv2
import numpy as np
import numpy.typing as npt
import platform
import glob
import time
import re
import weakref
import datetime
import threading
from typing import Any, Optional
from cv2.typing import MatLike

from .utilities.logger import log_message
from .utilities.image_processing import crop_and_resize

# USB ids of the GelSight Mini (as shown by `lsusb`)
GELSIGHT_USB_ID = ("0c45", "636d")
# ioctl request from <linux/usbdevice_fs.h>
USBDEVFS_RESET = 0x5514
# Must exceed OpenCV's blocking read timeout (10 s if the setting above is ignored)
THREAD_JOIN_TIMEOUT = 12.0
# Longer than the kernel's default USB autosuspend delay (2 s), so that the closed
# device may be suspended and resumed, which needs no special permissions
RECOVERY_DELAY = 3.0


class Camera:
    def __init__(self, device):
        self.device = device
        self.cap = None

    def open(self) -> None:
        self.release()

        # Explicitly set the backend for stability
        # Windows: CAP_DSHOW is generally more stable for UVC cameras
        # Linux: CAP_V4L2 is the standard
        os_name = platform.system()
        backend = cv2.CAP_DSHOW if os_name == "Windows" else cv2.CAP_V4L2

        self.cap = cv2.VideoCapture(self.device, backend)

        if not self.cap.isOpened():
            self.release()
            raise RuntimeError(f"Could not open camera device: {self.device}")

    def read_frame(self) -> MatLike:
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Camera is not open.")

        for _ in range(3):
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return frame
            time.sleep(0.02)  # Reduced sleep for better responsiveness

        raise RuntimeError("Failed to read frame from device.")

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @staticmethod
    def list_devices() -> dict:
        devices = {}
        os_name = platform.system()
        if os_name == "Linux":
            # Each sensor exposes two nodes, only "index0" delivers images.
            # Sorted, since glob order is arbitrary.
            paths = glob.glob("/dev/v4l/by-id/*GelSight*-video-index0")
            for idx, path in enumerate(sorted(paths)):
                devices[idx] = path
        else:
            for idx in range(6):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    devices[idx] = f"Camera {idx}"
                    cap.release()
        return devices

    @staticmethod
    def find_cameras_windows(camera_name):
        from pygrabber.dshow_graph import FilterGraph

        graph = FilterGraph()
        allcams = graph.get_input_devices()
        description = ""
        for cam in allcams:
            if camera_name in cam:
                description = cam

        try:
            device = allcams.index(description)
        except ValueError:
            log_message(f"Device {camera_name} not found in list: {allcams}")
            return None, None

        return (device, description)

    @staticmethod
    def find_holders(device: str) -> list[str]:
        """Linux: lists other processes (visible to this user) using the device."""
        target = os.path.realpath(device)
        holders = []
        for fd_dir in glob.glob("/proc/[0-9]*/fd"):
            pid = fd_dir.split("/")[2]
            if int(pid) == os.getpid():
                continue
            try:
                links = [os.path.realpath(os.path.join(fd_dir, fd)) for fd in os.listdir(fd_dir)]
                if target not in links:
                    continue
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
            except OSError:  # process ended or belongs to another user
                continue
            holders.append(f"PID {pid} ({cmd})")
        return holders

    @staticmethod
    def reset_usb(device: str) -> bool:
        """Linux: software equivalent of replugging. Returns True if a reset was sent.

        Needs write access to the USB device, see udev/70-gelsight-mini.rules.
        The device must not be open while calling this.
        """
        import fcntl

        def read_attr(directory, name):
            with open(os.path.join(directory, name)) as f:
                return f.read().strip()

        try:
            node = os.path.basename(os.path.realpath(device))
            path = os.path.realpath(f"/sys/class/video4linux/{node}/device")
            while path != "/" and not os.path.exists(os.path.join(path, "devnum")):
                path = os.path.dirname(path)
            if path == "/":
                log_message(f"No USB device found for {device}.")
                return False

            usb_id = (read_attr(path, "idVendor"), read_attr(path, "idProduct"))
            if usb_id != GELSIGHT_USB_ID:
                log_message(f"Not resetting {device}: not a GelSight Mini {usb_id}.")
                return False

            bus, dev = int(read_attr(path, "busnum")), int(read_attr(path, "devnum"))
            fd = os.open(f"/dev/bus/usb/{bus:03d}/{dev:03d}", os.O_WRONLY)
            try:
                fcntl.ioctl(fd, USBDEVFS_RESET, 0)
            finally:
                os.close(fd)
        except PermissionError:
            log_message(
                "No permission to reset the sensor over USB. Install "
                "udev/70-gelsight-mini.rules once (see README) to enable this."
            )
            return False
        except OSError as e:
            log_message(f"USB reset failed: {e}")
            return False

        log_message(f"USB reset sent to {device}.")
        return True


class GelSightMini:
    def __init__(
        self,
        target_width: int = 320,
        target_height: int = 240,
        border_fraction: float = 0.15,
    ):
        self.camera: Camera = None
        self.recording: bool = False
        self.record_filepath: str = None
        self.frame_count: int = 0
        self.time_prev: float = time.time()
        self.fps: float = 0
        self.current_frame: MatLike = None
        self.target_width: int = target_width
        self.target_height: int = target_height
        self.border_fraction: float = border_fraction
        self.video_writer = None
        self.serial_number = None
        self._device_idx = None
        self._device_selected = False

        # Background image of sensor -> tactile RGB image without contact
        self.background_img: MatLike | None = None

        # THREADING IMPROVEMENTS
        # Each capture thread has its own stop event, so an old thread can never
        # be revived by starting a new one.
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._device_path: str | None = None
        self._frame_lock = threading.Lock()
        self._latest_raw_frame = None
        self._latest_frame_time = 0.0  # time.monotonic() of _latest_raw_frame

        # Release the camera on normal exit and on uncaught exceptions
        # (cannot cover SIGKILL, e.g. "Stop" in the VS Code debugger).
        atexit.register(GelSightMini._stop_at_exit, weakref.ref(self))

    @staticmethod
    def _stop_at_exit(ref: "weakref.ref[GelSightMini]") -> None:
        sensor = ref()
        if sensor is not None and sensor.camera is not None:
            sensor.stop()

    def __enter__(self):
        """Allows the class to be used with the 'with' statement."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Automatically calls stop() when exiting the 'with' block."""
        self.stop()

    def get_device_list(self) -> dict:
        return Camera.list_devices()

    def select_device(
        self,
        device_idx: int | None = None,
        max_attempts=5,
        retry_delay=1.0,
        try_all_devices=True,
    ) -> None:
        self._device_selected = False

        self._stop_capture()
        self._stop_event = threading.Event()
        self._latest_raw_frame = None
        self._device_path = None

        devices: dict[int, str] = self.get_device_list() if try_all_devices else {}
        candidates = []

        if device_idx is not None:
            candidates.append(device_idx)

        candidates.extend(idx for idx in devices.keys() if idx not in candidates)

        # If no index was specified and no devices were listed, try the default.
        if not candidates:
            candidates = [None]

        last_error = None

        for idx in candidates:
            self._device_idx = idx
            last_error = self._connect_device(
                device_idx=idx,
                max_attempts=max_attempts,
                retry_delay=retry_delay,
            )

            if last_error is None:
                return

            log_message(f"Could not connect to device {idx}; trying another device...")

        raise RuntimeError(
            f"Could not connect to any camera after {max_attempts} attempts per device."
        ) from last_error

    def _connect_device(
        self,
        device_idx: int | None = None,
        max_attempts: int = 3,
        retry_delay: float = 1.0,
        device_path: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> Exception | None:
        """Opens the camera and makes sure that it delivers frames.

        Returns None on success, otherwise the last error.
        """
        if stop_event is None:
            stop_event = self._stop_event
        is_linux = platform.system() == "Linux"
        last_error: Exception | None = None
        reset_tried = False

        for attempt in range(1, max_attempts + 1):
            if stop_event.is_set():
                return last_error or RuntimeError("Connecting was cancelled.")

            candidate = None
            device_id = None
            try:
                device_id = self._resolve_device(device_idx, device_path)
                candidate = Camera(device=device_id)
                candidate.open()

                candidate.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                candidate.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

                # A stuck sensor can be opened, but does not deliver frames.
                ret, frame = candidate.cap.read()
                if not ret or frame is None:
                    raise RuntimeError("Device opened, but delivers no frames.")
                if stop_event.is_set():
                    raise RuntimeError("Connecting was cancelled.")

                self.camera = candidate
                self._device_path = device_id if is_linux else None
                self._device_selected = True
                log_message(
                    f"Camera opened successfully on attempt {attempt}/{max_attempts}. Device {device_idx}: {device_id}."
                )
                return None

            except Exception as e:
                last_error = e
                if candidate is not None:
                    candidate.release()
                self.camera = None
                log_message(f"Camera open attempt {attempt}/{max_attempts} failed: {e}")

            can_retry = attempt < max_attempts and not stop_event.is_set()
            delay = retry_delay
            if is_linux and device_id is not None and os.path.exists(device_id):
                holders = Camera.find_holders(device_id)
                if holders:
                    last_error = RuntimeError(
                        f"{device_id} is in use by {', '.join(holders)}."
                    )
                    log_message(f"{last_error} Close it to free the sensor.")
                elif can_retry:
                    if not reset_tried:
                        reset_tried = True
                        if Camera.reset_usb(device_id):
                            self._wait_for_device(device_id, stop_event)
                    delay = max(retry_delay, RECOVERY_DELAY)

            if not can_retry:
                break
            stop_event.wait(delay)

        return last_error

    def _resolve_device(self, device_idx: int | None, device_path: str | None):
        if device_path is not None:
            if not os.path.exists(device_path):
                raise RuntimeError(f"{device_path} is not connected.")
            return device_path

        os_name = platform.system()
        device_id = device_idx

        if os_name == "Windows" and device_idx is None:
            device_id, desc = Camera.find_cameras_windows("GelSight Mini")
            if device_id is not None and desc:
                match = re.search(r"[A-Z0-9]{4}-[A-Z0-9]{4}", desc)
                if match:
                    self.serial_number = match.group()

        elif os_name == "Linux":
            index = 0 if device_idx is None else device_idx
            devices = Camera.list_devices()
            if index not in devices:
                raise RuntimeError(f"No camera at index {index}.")
            device_id = devices[index]

        if device_id is None:
            raise RuntimeError("Resolved camera device is None.")
        return device_id

    @staticmethod
    def _wait_for_device(
        path: str, stop_event: threading.Event, timeout: float = 5.0
    ) -> bool:
        """Waits until the device link is back after a USB reset."""
        deadline = time.monotonic() + timeout
        # The link may still be the old one right after the reset.
        stop_event.wait(0.5)
        while not os.path.exists(path):
            if time.monotonic() > deadline or stop_event.wait(0.1):
                return False
        return True

    def _reconnect_camera(self, stop_event: threading.Event) -> None:
        """Reconnects to the same device. Only called by the capture thread."""
        log_message("Attempting to reconnect camera...")
        camera, self.camera = self.camera, None
        if camera is not None:
            camera.release()

        delay = 1.0
        while not stop_event.wait(delay):
            error = self._connect_device(
                self._device_idx,
                max_attempts=2,
                device_path=self._device_path,
                stop_event=stop_event,
            )
            if error is None:
                try:
                    # the first frames after opening are black, don't publish them
                    self._read_settled_frame()
                    return
                except Exception as e:
                    log_message(f"No frames after reconnecting: {e}")
                    camera, self.camera = self.camera, None
                    camera.release()
            delay = min(delay * 2, 10.0)

    def _capture_loop(self, stop_event: threading.Event) -> None:
        """Background thread to keep the USB buffer clear and capture latest frames.

        Owns the camera while running and releases it at the end.
        """
        last_frame_time = time.time()
        try:
            while not stop_event.is_set():
                try:
                    frame = self.camera.read_frame()
                except Exception as e:
                    log_message(f"Capture loop read error: {e}")
                    with self._frame_lock:
                        self._latest_raw_frame = None  # don't show a frozen image
                    self.fps = 0
                    self._reconnect_camera(stop_event)
                    last_frame_time = time.time()
                    continue

                now = time.time()
                dt = now - last_frame_time
                if dt > 0:
                    self.fps = 1.0 / dt
                last_frame_time = now

                with self._frame_lock:
                    self._latest_raw_frame = frame
                    self._latest_frame_time = time.monotonic()
        finally:
            camera, self.camera = self.camera, None
            if camera is not None:
                camera.release()

    def _read_settled_frame(self) -> MatLike:
        """Skips the initial (black) frames."""
        for _ in range(10):
            self.camera.read_frame()
        return self.camera.read_frame()

    def start(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return

        if not self.camera:
            log_message("Please select a device first!")
            return

        self.recording = False

        # Flush initial black frames
        print("Starting camera stream.")
        try:
            raw_frame = self._read_settled_frame()
        except RuntimeError as e:
            log_message(f"No frames from the camera ({e}), reconnecting...")
            self.camera.release()
            self.camera = None
            error = self._connect_device(
                self._device_idx, max_attempts=3, device_path=self._device_path
            )
            if error is not None:
                raise RuntimeError("Could not start the camera stream.") from error
            raw_frame = self._read_settled_frame()

        self.background_img = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        self.background_img = crop_and_resize(
            image=self.background_img,
            target_size=(self.target_width, self.target_height),
            border_fraction=self.border_fraction,
        )
        # cv2.imshow("bg img ",  cv2.cvtColor(self.background_img, cv2.COLOR_RGB2BGR))

        # IMPROVEMENT: Start the background capture thread
        self._stop_event = threading.Event()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, args=(self._stop_event,), daemon=True
        )
        self._capture_thread.start()
        self.frame_count = 0

    def _stop_capture(self) -> None:
        self._stop_event.set()
        thread = self._capture_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=THREAD_JOIN_TIMEOUT)
            if thread.is_alive():
                # Releasing during a read is unsafe. The thread releases the
                # camera itself as soon as the read returns.
                raise RuntimeError("Capture thread is still blocked in a read.")
        self._capture_thread = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def stop(self) -> None:
        """Stop the capture thread and release resources. Can be called repeatedly."""
        if self.recording:
            self.stop_recording()
        try:
            self._stop_capture()
        except RuntimeError as e:
            log_message(str(e))
            return
        with self._frame_lock:
            self._latest_raw_frame = None
        log_message("Camera resources released.")

    def start_recording(self, filepath: str = None) -> None:
        if not self.camera:
            log_message("Please select a device first!")
            return

        if filepath is None or not os.path.isdir(filepath):
            filepath = self.create_folder()

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(filepath, f"recording_{timestamp}.mp4")

        fps = self.fps if self.fps > 0 else 30
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(
            filepath, fourcc, fps, (self.target_width, self.target_height)
        )
        self.record_filepath = filepath
        self.recording = True
        self.frame_count = 0
        log_message(f"Started recording to {filepath}")

    def stop_recording(self) -> None:
        self.recording = False
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            log_message(f"Recording saved to {self.record_filepath}")
            self.record_filepath = None

    def frame_age(self) -> float:
        """Seconds since the newest frame was captured, inf if there is none.

        :meth:`update` returns the last frame as long as a read is blocked, use this to detect that.
        """
        with self._frame_lock:
            if self._latest_raw_frame is None:
                return float("inf")
            return time.monotonic() - self._latest_frame_time

    def update(self, dt: float) -> Optional[MatLike]:
        if not self._device_selected:
            return None

        with self._frame_lock:
            raw_frame = self._latest_raw_frame

        if raw_frame is None:
            return None

        self.current_frame = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        self.frame_count += 1
        self.current_frame = crop_and_resize(
            image=self.current_frame,
            target_size=(self.target_width, self.target_height),
            border_fraction=self.border_fraction,
        )

        if self.recording and self.video_writer is not None:
            self.video_writer.write(cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR))

        return self.current_frame

    def create_folder(self) -> str:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        folder_name = datetime.datetime.now().strftime("%Y-%m-%d")
        folder_path = os.path.join(desktop, folder_name)
        os.makedirs(folder_path, exist_ok=True)
        return folder_path

    def save_screenshot(self, filepath: str = None) -> bool:
        if filepath is None or self.current_frame is None:
            return False

        now = datetime.datetime.now()
        filename = os.path.join(
            filepath, f"screenshot_{now.strftime('%Y%m%d_%H%M%S')}.png"
        )

        try:
            cv2.imwrite(
                filename,
                cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR),
            )
            log_message(f"Screenshot saved to {filename}")
            return True
        except Exception as e:
            log_message(f"Failed to save image: {e}")
            return False
