"""3D reconstruction with a per pixel network (b, g, r, x, y) -> surface gradient angles.

Source and credit
-----------------
The network (:class:`BGRXYMLPNet`), its input features (:func:`image2bgrxys`), the meaning of its outputs and the
subtraction of the prediction on the background image are adapted from ``gs_sdk`` (``gs_sdk/gs_reconstruct.py``,
commit 2359f03):

    GelSight SDK, https://github.com/joehjhuang/gs_sdk
    Authors: Hung-Jui Huang, Ruihan Gao
    License: GNU General Public License v3.0

Changes with respect to ``gs_sdk`` (2026-11): class interface of this package's ``Reconstruction3D``, background
averaged over several frames, heights in mm, another surface integration and a different contact mask (color
difference to the background only).

Marker gels (``marker_gel=True``): the dark markers are found in every image and filled with the surrounding colors
before anything else, so the network only sees gel.

Models are trained with the calibration scripts of ``gs_sdk`` or TacEx; both save the plain state dict of the network.
They have to be trained on images cropped and resized like the ones they are used on, and ``mm_per_pixel`` refers to
these images.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from gelsight import MODELS_DIR_PATH

from ..utilities.logger import log_message
from ..utilities.poisson_solver import poisson_dct_neumann


class BGRXYMLPNet(nn.Module):
    """Per pixel MLP (b, g, r, x, y) -> (atan(gx), atan(gy)). Adapted from ``gs_sdk``."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 32)
        self.fc4 = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


def image2bgrxys(image_bgr: np.ndarray) -> np.ndarray:
    """(H, W, 5) features (b, g, r, x, y) in [0, 1] of a uint8 BGR image. Adapted from ``gs_sdk``."""
    height, width = image_bgr.shape[:2]
    xx, yy = np.meshgrid(
        np.linspace(0, 1, width, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, height, endpoint=False, dtype=np.float32),
    )
    return np.dstack([image_bgr.astype(np.float32) / 255.0, xx, yy])


def _blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of images (B, C, H, W), mirroring at the borders."""
    radius = int(4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=images.dtype, device=images.device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = (kernel / kernel.sum()).expand(images.shape[1], 1, 1, -1)
    for dim in (2, 3):
        size = images.shape[dim]
        edges = images.narrow(dim, 0, radius).flip(dim), images.narrow(dim, size - radius, radius).flip(dim)
        padded = torch.cat([edges[0], images, edges[1]], dim=dim)
        weights = kernel.transpose(2, 3) if dim == 2 else kernel
        images = F.conv2d(padded, weights, groups=images.shape[1])
    return images


def no_contact_mask(
    image: torch.Tensor,
    background: torch.Tensor,
    threshold: float = 8.0,
    sigma_px: float = 2.0,
    dilate_px: int = 8,
) -> torch.Tensor:
    """Pixels (..., H, W) where images look like their background images (float tensors (..., H, W, 3) in 8 bit
    levels).

    A pixel changed if the color difference to the background, smoothed with ``sigma_px``, exceeds ``threshold``
    (8 bit levels). Changed regions are grown by ``dilate_px``.
    """
    difference = image - background
    shape = difference.shape[:-1]
    difference = _blur(difference.reshape(-1, *difference.shape[-3:]).permute(0, 3, 1, 2), sigma_px)
    changed = (torch.linalg.vector_norm(difference, dim=1, keepdim=True) > threshold).float()
    return (F.max_pool2d(changed, 2 * dilate_px + 1, stride=1, padding=dilate_px) == 0).reshape(shape)


def find_markers(image: torch.Tensor, darkness: float = 0.75, sigma_px: float = 20.0, dilate_px: int = 3) -> torch.Tensor:
    """Pixels (H, W) of the markers in a float image (H, W, 3) of a marker gel.

    A pixel belongs to a marker if its brightest channel is below ``darkness`` times the mean around it (Gaussian,
    ``sigma_px``, larger than a marker). The markers are grown by ``dilate_px``, which also closes bright reflections
    inside them. The default sizes fit images 320 px wide.
    """
    brightness = image.amax(dim=-1)[None, None]
    dark = (brightness < darkness * _blur(brightness, sigma_px)).float()
    return F.max_pool2d(dark, 2 * dilate_px + 1, stride=1, padding=dilate_px)[0, 0] > 0


def fill_markers(image: torch.Tensor, markers: torch.Tensor, sigma_px: float = 6.0, iterations: int = 10) -> torch.Tensor:
    """Image (H, W, 3) with the ``markers`` pixels (H, W) replaced by colors interpolated from the pixels around them.

    First the Gaussian weighted mean (``sigma_px``) of the other pixels, then smoothed ``iterations`` times (only the
    marker pixels change), which continues color gradients across the markers.
    """
    channels = image.permute(2, 0, 1)[None]
    hole = markers[None, None]
    valid = (~hole).to(image.dtype)
    filled = _blur(channels * valid, sigma_px) / _blur(valid, sigma_px).clamp(min=1e-6)
    filled = torch.where(hole, filled, channels)
    for _ in range(iterations):
        filled = torch.where(hole, _blur(filled, sigma_px / 3.0), channels)
    return filled[0].permute(1, 2, 0)


def fill_holes(mask: torch.Tensor) -> torch.Tensor:
    """Masks (B, H, W) with their holes filled: pixels which are not 4-connected to the image border through unmasked
    pixels (as ``scipy.ndimage.binary_fill_holes``)."""
    free = ~mask
    outside = free.clone()
    outside[:, 1:-1, 1:-1] = False
    # masked pixels split rows and columns into segments, which share an index (clamped for fully masked lines)
    segments = [(dim, mask.long().cumsum(dim).clamp(max=mask.shape[dim] - 1)) for dim in (2, 1)]
    while True:
        previous = outside
        for dim, index in segments:
            # a segment with an outside pixel is outside as a whole
            reached = torch.zeros_like(index, dtype=torch.uint8)
            reached = reached.scatter_reduce(dim, index, outside.to(torch.uint8), "amax")
            outside = reached.gather(dim, index).bool() & free
        if torch.equal(outside, previous):
            return ~outside


def _contact_masks(
    height_mm: torch.Tensor, changed: torch.Tensor | None, min_depth_mm: float | torch.Tensor, sigma_px: float = 1.0
) -> torch.Tensor:
    """:func:`contact_mask` for height maps (B, H, W), on their device. ``min_depth_mm`` can be given per map (B,)."""
    smooth = _blur(height_mm[:, None], sigma_px)
    padded = F.pad(smooth, (1, 1, 1, 1), mode="replicate")
    laplacian = (
        padded[..., 1:-1, 2:] + padded[..., 1:-1, :-2] + padded[..., 2:, 1:-1] + padded[..., :-2, 1:-1] - 4.0 * smooth
    )
    min_depth = torch.as_tensor(min_depth_mm, dtype=height_mm.dtype, device=height_mm.device).reshape(-1, 1, 1)
    mask = (laplacian[:, 0] > 0) & (height_mm < -min_depth)
    if changed is not None:
        mask &= changed
    # opening with a 3x3 square
    opened = -F.max_pool2d(-mask[:, None].float(), 3, stride=1, padding=1)
    return fill_holes(F.max_pool2d(opened, 3, stride=1, padding=1)[:, 0] > 0)


def contact_mask(
    height_mm: torch.Tensor, changed: torch.Tensor | None = None, min_depth_mm: float = 0.15, sigma_px: float = 1.0
) -> np.ndarray:
    """Pixels (H, W) of a reconstructed height map (0: untouched gel) where the object touches the gel.

    A reconstruction shows the gel, which also slopes down around an object. There it flattens out towards the
    untouched gel, while on the (convex) parts of an object it curves like a bowl. A pixel is in contact if the smoothed
    surface curves like a bowl (positive Laplacian) and is deeper than ``min_depth_mm``. Small specks are removed and
    enclosed holes filled. Only an estimate: shallower contacts, flat faces and concave parts can be missed.
    ``changed`` (H, W) restricts it to these pixels.
    """
    changed = None if changed is None else changed[None]
    return _contact_masks(height_mm[None], changed, min_depth_mm, sigma_px)[0].cpu().numpy()


class Reconstruction3D:
    """Height map in mm from tactile images, with a :class:`BGRXYMLPNet`.

    The first images are used for zeroing: they are averaged to the background image, so the sensor must not be touched
    until :attr:`ready` is True. Alternatively, set it with :meth:`set_background`.

    All images are uint8 BGR (``GelSightMini`` returns RGB, convert it first).

    Args:
        image_width: Input image width.
        image_height: Input image height.
        use_gpu: Run on the GPU if available.
        net_path: State dict of a trained :class:`BGRXYMLPNet`. Default: ``models/nnmini.pth``.
        mm_per_pixel: Size of an image pixel on the gel.
        num_background_frames: Images averaged for the background.
        bg_threshold: Color difference (8 bit) to the background below which a pixel counts as not touched; its
            gradient is set to zero, which reduces drift away from the contact. None integrates all predictions.
        marker_gel: The gel has (dark) markers, which are removed from the images, see :func:`find_markers`.
        marker_darkness: A pixel darker than this fraction of its surroundings belongs to a marker.
    """

    def __init__(
        self,
        image_width: int,
        image_height: int,
        use_gpu: bool = True,
        net_path: str | None = None,
        mm_per_pixel: float = 0.0634,
        num_background_frames: int = 50,
        bg_threshold: float | None = 8.0,
        marker_gel: bool = False,
        marker_darkness: float = 0.75,
    ) -> None:
        if mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be positive.")
        self.image_shape = (image_height, image_width, 3)
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.mm_per_pixel = mm_per_pixel
        self.num_background_frames = num_background_frames
        self.bg_threshold = bg_threshold
        self.marker_gel = marker_gel
        self.marker_darkness = marker_darkness
        self.marker_mask: np.ndarray | None = None
        """Marker pixels (H, W) of the last image passed to :meth:`get_depthmap` (marker gels only)."""
        self.background: np.ndarray | None = None
        self._background_gradients: np.ndarray | None = None
        self._background_frames: list[np.ndarray] = []
        self.net = self.load_nn(net_path or str(Path(MODELS_DIR_PATH) / "nnmini.pth"))

        # normalized pixel positions and the image border, kept on the device
        xx, yy = np.meshgrid(
            np.linspace(0, 1, image_width, endpoint=False, dtype=np.float32),
            np.linspace(0, 1, image_height, endpoint=False, dtype=np.float32),
        )
        self._grid = torch.from_numpy(np.dstack([xx, yy])).to(self.device)
        self._border = torch.ones((image_height, image_width), dtype=torch.bool, device=self.device)
        self._border[12:-12, 12:-12] = False

    @property
    def ready(self) -> bool:
        return self.background is not None

    def load_nn(self, net_path: str) -> BGRXYMLPNet:
        """Network of a state dict file."""
        net = BGRXYMLPNet().to(self.device)
        net.load_state_dict(torch.load(net_path, map_location=self.device, weights_only=True))
        return net.eval()

    def _to_device(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(image)).to(self.device).float()

    def _remove_markers(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Image without markers and their pixels. Unchanged image and None for a gel without markers."""
        if not self.marker_gel:
            return image, None
        scale = self.image_shape[1] / 320.0
        markers = find_markers(image, self.marker_darkness, 20.0 * scale, round(3 * scale))
        return fill_markers(image, markers, 6.0 * scale), markers

    def _predict(self, image: torch.Tensor) -> torch.Tensor:
        """Uncorrected gradients (..., H, W, 2) of BGR images (..., H, W, 3) on the device."""
        features = torch.cat([image / 255.0, self._grid.expand(*image.shape[:-1], 2)], dim=-1)
        return self._predict_features(features.reshape(-1, 5)).reshape(*image.shape[:-1], 2)

    def _predict_features(self, features: torch.Tensor) -> torch.Tensor:
        """Uncorrected gradients (N, 2) of the features (N, 5) of N pixels."""
        with torch.no_grad():
            return torch.tan(self.net(features).clamp(-1.5, 1.5))

    def predict_gradients(self, image: np.ndarray) -> np.ndarray:
        """Uncorrected gradients (H, W, 2) per pixel step of a BGR image."""
        return self._predict(self._remove_markers(self._to_device(image))[0]).cpu().numpy()

    def set_background(self, image: np.ndarray) -> None:
        """Sets the image without contact, whose prediction is subtracted from all following ones."""
        self.background = image.copy()
        self._background = self._remove_markers(self._to_device(image))[0]
        self._background_gradients = self._predict(self._background)

    def get_contact_area(
        self, depth_map: np.ndarray, changed_mask: np.ndarray, min_depth_mm: float = 0.15
    ) -> np.ndarray:
        """Estimate (H, W) of where the object touches the gel, see :func:`contact_mask`.

        Args:
            depth_map: Heights in mm of :meth:`get_depthmap`.
            changed_mask: Contact mask of :meth:`get_depthmap` (all pixels differing from the background).
            min_depth_mm: Shallower pixels are not counted as contact.
        """
        height = torch.as_tensor(depth_map, dtype=torch.float32, device=self.device)
        changed = torch.as_tensor(changed_mask, device=self.device)
        return contact_mask(height, changed, min_depth_mm)

    def get_contact_outputs(
        self, depth_map: np.ndarray, changed_mask: np.ndarray, min_depth_mm: float = 0.15
    ) -> dict[str, np.ndarray]:
        """Contact outputs in the format of the TacEx contact simulator.

        Args:
            depth_map: Heights in mm of :meth:`get_depthmap`.
            changed_mask: Contact mask of :meth:`get_depthmap` (all pixels differing from the background).
            min_depth_mm: Shallower pixels are not counted as contact (``threshold_mm`` in TacEx).

        Returns:
            float32 arrays (H, W):

            - ``contact_depth``: indentation in mm (positive), 0 outside of contacts.
            - ``contact_mask``: 1 in contact, 0 elsewhere. An estimate, see :func:`contact_mask`.
        """
        mask = self.get_contact_area(depth_map, changed_mask, min_depth_mm)
        return {
            "contact_depth": np.where(mask, np.maximum(-depth_map, 0.0), 0.0).astype(np.float32),
            "contact_mask": mask.astype(np.float32),
        }

    def get_depthmap(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reconstructs the surface of the gel.

        Args:
            image: BGR image.

        Returns:
            - depth_map: Height in mm relative to the untouched gel; indentations are negative.
            - contact_mask: Pixels differing from the background (all pixels if ``bg_threshold`` is None). This
              includes the deformed gel around the actual contact.
            - gradient_x: Gradient along the columns (dimensionless).
            - gradient_y: Gradient along the rows (dimensionless).

            All zero while the background is collected.
        """
        if image.shape != self.image_shape:
            raise ValueError(f"Expected images of shape {self.image_shape}, got {image.shape}.")

        if not self.ready:
            if not self._background_frames:
                log_message("Zeroing depth. Please do not touch the sensor...")
            self._background_frames.append(image.astype(np.float32))
            if len(self._background_frames) >= self.num_background_frames:
                mean = np.mean(self._background_frames, axis=0)
                self.set_background(mean.round().astype(np.uint8))
                self._background_frames = []
                log_message("Sensor is ready to use.")
            zeros = np.zeros(image.shape[:2])
            return zeros, zeros.astype(bool), zeros.copy(), zeros.copy()

        tensor, markers = self._remove_markers(self._to_device(image))
        if markers is not None:
            self.marker_mask = markers.cpu().numpy()
        height_mm, changed, gradients = self._reconstruct(
            tensor[None], self._background[None], self._background_gradients[None]
        )
        # a single transfer back to the CPU
        result = torch.stack([height_mm[0], changed[0].float(), gradients[0, ..., 0], gradients[0, ..., 1]])
        depth_map, contact_mask, gradient_x, gradient_y = result.cpu().numpy()
        return depth_map, contact_mask.astype(bool), gradient_x, gradient_y

    def _reconstruct(
        self, images: torch.Tensor, backgrounds: torch.Tensor, background_gradients: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Heights in mm (B, H, W), changed pixels (B, H, W) and gradients (B, H, W, 2) of marker free images
        (B, H, W, 3) on the device."""
        if self.bg_threshold is None:
            untouched = torch.zeros(images.shape[:3], dtype=torch.bool, device=self.device)
            gradients = self._predict(images) - background_gradients
        else:
            untouched = no_contact_mask(images, backgrounds, self.bg_threshold)
            # untouched pixels are flat: the network only has to run on the changed ones
            changed = ~untouched
            grid = self._grid.expand(*images.shape[:3], 2)
            features = torch.cat([images[changed] / 255.0, grid[changed]], dim=-1)
            gradients = torch.zeros_like(background_gradients)
            gradients[changed] = self._predict_features(features) - background_gradients[changed]
        height_px = poisson_dct_neumann(gradients[..., 0], gradients[..., 1])

        # zero height: median of the untouched pixels near the image border, of the whole border if there are too few
        reference = untouched[:, self._border]
        reference |= (reference.sum(dim=1) < 0.05 * reference.shape[1])[:, None]
        values = height_px[:, self._border].masked_fill(~reference, torch.inf).sort(dim=1).values
        last = reference.sum(dim=1, keepdim=True) - 1
        median = 0.5 * (values.gather(1, last // 2) + values.gather(1, (last + 1) // 2))
        height_px = height_px - median[:, :, None]
        return height_px * self.mm_per_pixel, ~untouched, gradients

    def prepare_backgrounds(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Background data of :meth:`get_contact_outputs_batch` from images without contact.

        Args:
            images: BGR images (B, H, W, 3) in 8 bit levels (any dtype), without markers.

        Returns:
            The images as float (B, H, W, 3) and the gradients predicted for them (B, H, W, 2), on the device.
        """
        images = images.to(self.device).float()
        return images, self._predict(images)

    def get_contact_outputs_batch(
        self,
        images: torch.Tensor,
        backgrounds: torch.Tensor,
        background_gradients: torch.Tensor,
        min_depth_mm: float | torch.Tensor = 0.15,
    ) -> dict[str, torch.Tensor]:
        """:meth:`get_depthmap` and :meth:`get_contact_outputs` for a batch of images, entirely on the device.

        Independent of the background of this instance, each image has its own. Marker gels are not supported. The
        memory use grows with the batch size, so split large batches.

        Args:
            images: BGR images (B, H, W, 3) in 8 bit levels (any dtype).
            backgrounds: Their no-contact images, from :meth:`prepare_backgrounds`.
            background_gradients: From :meth:`prepare_backgrounds`.
            min_depth_mm: Shallower pixels are not counted as contact. One value, or one per image (B,).

        Returns:
            float32 tensors (B, H, W) ``contact_depth`` and ``contact_mask`` on the device.
        """
        if self.marker_gel:
            raise NotImplementedError("Batched reconstruction does not support marker gels.")
        if images.shape[1:] != self.image_shape:
            raise ValueError(f"Expected images of shape (B, *{self.image_shape}), got {tuple(images.shape)}.")
        height_mm, changed, _ = self._reconstruct(images.to(self.device).float(), backgrounds, background_gradients)
        mask = _contact_masks(height_mm, changed, min_depth_mm)
        return {"contact_depth": torch.where(mask, (-height_mm).clamp(min=0.0), 0.0), "contact_mask": mask.float()}
