"""Marker forces of a real sensor, the counterpart of TacEx's ``marker_force`` output (TacSL simulation approach).

Both are (markers, 3) arrays in the same marker order: shear x (right) and shear y (down) in the camera image, and the
normal part in [0, 1]. A real sensor measures no forces: the shear is the marker displacement in mm and the normal part
the indentation depth in mm (optional), both divided by fixed scales. Calibrate these scales (or the simulation's)
once; do not normalize per frame, which removes the magnitude and blows up the tracking noise without contact.

The drawing functions are copies of the ones in TacEx
(``tacex/simulation_approaches/tacsl/force_field_image.py``): keep them identical.

Usage with :class:`~gelsight.marker_tracker.MarkerTracker`, initialized on a frame without contact::

    initial = np.stack([tracker.Ox, tracker.Oy], axis=1)
    # same marker order as in the simulation: the file of TacEx's scripts/tools/detect_marker_positions.py
    sim = np.array(json.load(open("markers_positions.json"))["positions"])
    order = np.linalg.norm(sim[:, None] - initial[None], axis=-1).argmin(axis=1)

    current, _ = tracker.track_markers_with_optical_flow(frame.copy())  # draws into its input
    if len(current) == len(initial):  # lost markers are dropped, then the order is unknown
        initial_s, current_s = initial[order], current[order]
        forces = marker_force(initial_s, current_s)
        image = marker_force_image(forces, initial_s)
"""

import numpy as np
import torch


def marker_force(
    initial_pos: np.ndarray,
    current_pos: np.ndarray,
    height_map_mm: np.ndarray | None = None,
    mm_per_pixel: float = 0.0634,
    shear_mm_scale: float = 0.5,
    depth_max_mm: float = 1.0,
    pool_radius_mm: float = 1.0,
) -> np.ndarray:
    """Marker forces of one frame.

    Args:
        initial_pos: Marker positions (M, 2) as (x, y) pixels without contact.
        current_pos: Current positions (M, 2) of the same markers, in the same order.
        height_map_mm: Optional height map (height, width) of the camera image in mm, indentations negative, e.g. of
            ``Reconstruction3D(..., marker_gel=True)``. Without it the normal part is zero.
        mm_per_pixel: Size of a camera image pixel on the gel.
        shear_mm_scale: Marker displacement which gives a shear of 1.
        depth_max_mm: Indentation depth which gives a normal part of 1.
        pool_radius_mm: The depth is averaged within this distance of the initial marker position (as the simulation
            averages its forces).

    Returns:
        (M, 3) float32: shear x, shear y, normal.
    """
    initial_pos = np.asarray(initial_pos, dtype=float)
    current_pos = np.asarray(current_pos, dtype=float)
    if initial_pos.shape != current_pos.shape or initial_pos.ndim != 2 or initial_pos.shape[1] != 2:
        raise ValueError(
            f"Expected two (M, 2) arrays of the same markers, got {initial_pos.shape} and {current_pos.shape}."
        )
    forces = np.zeros((len(initial_pos), 3), dtype=np.float32)
    forces[:, :2] = (current_pos - initial_pos) * mm_per_pixel / shear_mm_scale

    if height_map_mm is not None:
        radius = pool_radius_mm / mm_per_pixel
        r = int(radius)
        height, width = height_map_mm.shape
        for i, (x, y) in enumerate(initial_pos):
            x0, x1 = max(int(x) - r, 0), min(int(x) + r + 2, width)
            y0, y1 = max(int(y) - r, 0), min(int(y) + r + 2, height)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
            if disk.any():
                depth = np.clip(-height_map_mm[y0:y1, x0:x1][disk], 0.0, None).mean()
                forces[i, 2] = min(depth / depth_max_mm, 1.0)
    return forces


def marker_force_image(
    forces: np.ndarray,
    initial_pos: np.ndarray,
    image_size: tuple[int, int] = (320, 240),
    arrow_px: float = 30.0,
    max_arrow: float = 2.0,
) -> np.ndarray:
    """RGB uint8 image (height, width, 3) of marker forces (M, 3), see :func:`draw_marker_force`.

    Use the marker image size, ``vis_marker_arrow_px`` and ``vis_max_arrow_cells`` of the simulation.
    """
    image = draw_marker_force(
        torch.as_tensor(forces, dtype=torch.float32)[None],
        torch.as_tensor(initial_pos, dtype=torch.float32),
        image_size,
        arrow_px,
        max_arrow,
    )[0]
    return (image * 255).to(torch.uint8).numpy()


def draw_arrows(
    starts: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    image_size: tuple[int, int],
    line_radius: float,
    max_length: float,
) -> torch.Tensor:
    """Draws arrow images, batched on the device of the inputs.

    Looks like one ``cv2.arrowedLine`` per arrow, later ones drawn over earlier ones.

    Args:
        starts: (P, 2) start pixels (y, x) of the arrows, the same in every image.
        vectors: (B, P, 2) arrows (down, right) in pixels.
        values: (B, P) in [0, 1], the arrow color from green (0) to red (1).
        image_size: (height, width) of the images.
        line_radius: Half the line width in pixels.
        max_length: Longer arrows are shortened to this length (pixels). The cost grows with it.

    Returns:
        RGB images (B, height, width, 3) in [0, 1].
    """
    height, width = image_size
    batch, num = values.shape
    device = values.device
    radius = max(line_radius, 0.5)
    step = max(radius, 1.0)  # distance of the stamps along a line

    # pixel offsets of a stamp (a disk with the line width)
    r = torch.arange(-int(radius), int(radius) + 1, device=device)
    disk = torch.cartesian_prod(r, r)
    disk = disk[disk.square().sum(-1) <= radius**2]

    length = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    vec = (vectors * (max_length / length.clamp(min=max_length))).reshape(batch, num, 1, 2)
    # the two lines of the tip: 0.4 times the arrow, pointing back at +-45 degrees
    back = -0.4 * 0.5**0.5 * vec
    side = torch.stack([-back[..., 1], back[..., 0]], dim=-1)

    def along(max_length_px):
        return torch.linspace(0.0, 1.0, int(max_length_px / step) + 2, device=device)[:, None]

    t_shaft = along(max_length)
    t_tip = along(0.4 * max_length)

    start = starts.to(device).round().view(1, num, 1, 2)
    # 0: no arrow, else 1 + index of the arrow
    ids = torch.arange(1, num + 1, dtype=torch.int32, device=device)
    colors = torch.cat([values.new_full((batch, 1), -1.0), values], dim=1)
    images = values.new_zeros((batch, height, width, 3))

    # in chunks of about 16 million stamped pixels, to limit the memory use
    stamps = num * (len(t_shaft) + 2 * len(t_tip)) * len(disk)
    chunk = max(1, 16_000_000 // stamps)
    for first in range(0, batch, chunk):
        v, b, s = vec[first : first + chunk], back[first : first + chunk], side[first : first + chunk]
        n = len(v)
        # sample points on the three lines of every arrow: (n, P, samples, 2)
        points = torch.cat([t_shaft * v, v + t_tip * (b + s), v + t_tip * (b - s)], dim=2)
        pixels = (start + points).round().long()[:, :, :, None, :] + disk  # (n, P, samples, disk, 2)
        y, x = pixels[..., 0], pixels[..., 1]
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        offset = torch.arange(n, device=device).view(n, 1, 1, 1) * (height * width)
        # pixels outside of their image go into an extra last element
        index = torch.where(inside, offset + y * width + x, n * height * width)
        # the arrow with the highest index is on top
        owner = torch.zeros(n * height * width + 1, dtype=torch.int32, device=device)
        source = ids.view(1, -1, 1, 1).expand_as(index)
        owner.scatter_reduce_(0, index.flatten(), source.flatten(), reduce="amax")
        value = colors[first : first + chunk].gather(1, owner[:-1].view(n, -1).long()).view(n, height, width)
        drawn = value >= 0
        images[first : first + chunk, ..., 0] = value * drawn
        images[first : first + chunk, ..., 1] = (1.0 - value) * drawn
    return images


def draw_force_field(
    normal: torch.Tensor, shear: torch.Tensor, cell_size: int = 16, max_arrow_cells: float = 2.0
) -> torch.Tensor:
    """Draws force fields on a regular grid as arrow images, see :func:`draw_arrows`.

    Looks like Isaac Lab's ``compute_tactile_shear_image``, with lines about 0.2 cells wide.

    Args:
        normal: (B, rows, cols) in [0, 1].
        shear: (B, rows, cols, 2) arrows (down, right) in cells, starting at the cell centers.
        cell_size: Size (px) of one grid point.
        max_arrow_cells: Longer arrows are shortened to this length.

    Returns:
        RGB images (B, rows * cell_size, cols * cell_size, 3) in [0, 1].
    """
    batch, rows, cols = normal.shape
    cell = torch.cartesian_prod(
        torch.arange(rows, device=normal.device), torch.arange(cols, device=normal.device)
    )
    return draw_arrows(
        cell * cell_size + cell_size // 2,
        shear.reshape(batch, rows * cols, 2) * cell_size,
        normal.reshape(batch, rows * cols),
        (rows * cell_size, cols * cell_size),
        0.1 * cell_size,
        max_arrow_cells * cell_size,
    )


def draw_marker_force(
    forces: torch.Tensor,
    marker_pos: torch.Tensor,
    image_size: tuple[int, int] = (320, 240),
    arrow_px: float = 30.0,
    max_arrow: float = 2.0,
) -> torch.Tensor:
    """Draws marker forces as one arrow per marker, at its position without contact.

    Args:
        forces: (B, M, 3) per marker: shear x (right), shear y (down), normal in [0, 1].
        marker_pos: (M, 2) marker pixels (x, y) without contact.
        image_size: (width, height) of the images, which the marker pixels refer to.
        arrow_px: Length (px) of the arrow of a shear of 1.
        max_arrow: Larger shear is drawn with this magnitude.

    Returns:
        RGB images (B, height, width, 3) in [0, 1].
    """
    return draw_arrows(
        marker_pos.flip(-1),
        forces[..., :2].flip(-1) * arrow_px,
        forces[..., 2].clamp(0.0, 1.0),
        (image_size[1], image_size[0]),
        0.1 * arrow_px,
        max_arrow * arrow_px,
    )
