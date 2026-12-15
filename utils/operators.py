# operators.py

import numpy as np

def edge_length(point_map, threshold):
    """
    Args:
        point_map : (H, W, 3) float32
        threshold : float, distance in meters

    Returns:
        horiz : (H, W-1) bool
        verti : (H-1, W) bool

    True  = discontinuity
    False = continuity
    """
    horiz = np.linalg.norm(
        point_map[:, 1:] - point_map[:, :-1],
        axis=-1,
    ) > threshold

    verti = np.linalg.norm(
        point_map[1:, :] - point_map[:-1, :],
        axis=-1,
    ) > threshold

    return horiz, verti


def radial_derivative(point_map, threshold):
    """
    Args:
        point_map : (H, W, 3) float32
        threshold : float, radial variation in meters/pixel

    Returns:
        horiz : (H, W-1) bool
        verti : (H-1, W) bool

    True  = discontinuity
    False = continuity
    """
    radial = np.linalg.norm(point_map, axis=-1)  # (H, W)

    horiz = np.abs(radial[:, 1:] - radial[:, :-1]) > threshold
    verti = np.abs(radial[1:, :] - radial[:-1, :]) > threshold

    return horiz, verti


def radial_laplacian(point_map, threshold):
    """
    Args:
        point_map : (H, W, 3) float32
        threshold : float, minimum Laplacian contrast in m/pixel²

    Returns:
        horiz : (H, W-1) bool
        verti : (H-1, W) bool

    True  = discontinuity
    False = continuity
    """
    radial = np.linalg.norm(point_map, axis=-1)  # (H, W)
    padded = np.pad(radial, 1, mode="edge")  # (H+2, W+2)

    lap = (
        padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        - 4.0 * radial
    )  # (H, W)

    left = lap[:, :-1]
    right = lap[:, 1:]
    top = lap[:-1, :]
    bottom = lap[1:, :]

    horiz = (
        (left * right < 0)
        & (np.abs(left - right) > threshold)
    )

    verti = (
        (top * bottom < 0)
        & (np.abs(top - bottom) > threshold)
    )

    return horiz, verti

# smoke test
if __name__ == "__main__":
    from pathlib import Path
    from functools import partial
    from geometry import load_sample
    from visualize import visualize

    operators = {
        "edge_length": partial(edge_length, threshold=0.02),
        "radial_derivative": partial(radial_derivative, threshold=0.02),
        "radial_laplacian": partial(radial_laplacian, threshold=0.02),
    }

    operator_name = "radial_laplacian"
    operator_fn = operators[operator_name]

    row = []

    for path in sorted(Path("data").glob("*.npz")):
        pmap, rgb, rays, valid = load_sample(path)

        horiz, verti = operator_fn(pmap)

        row.append(
            (path.stem, pmap, rgb, rays, valid, horiz, verti)
        )

    rows = [row]
    row_labels = ["image", "point map", "detected continuity"]

    visualize(
        rows=rows,
        row_labels=row_labels,
        operator_name=operator_name,
    )