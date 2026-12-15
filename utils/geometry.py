# geometry.py

import numpy as np

def load_sample(path):
    """
    Returns:
        pmap  : (H, W, 3) float32, radial distance capped at 100 m
        rgb   : (H, W, 3) float32, RGB colors in [0, 1]
        rays  : (H, W, 3) float32, unit camera rays
        valid : (H, W) bool, geometry validity mask
    """
    with np.load(path) as data:
        rgb = data["rgb"]
        rays = data["rays"]
        valid = data["geometry_valid"]
        range_m = np.minimum(data["range_m"], 100.0)
        pmap = range_m[..., None] * rays

    return pmap, rgb, rays, valid


def build_graph(pmap, valid):
    """
    Args:
        pmap  : (H, W, 3) float32
        valid : (H, W) bool

    Returns:
        nodes : (N, 3) float32
        edges : (E, 2) int32

    N: number of valid pixels.
    E: number of undirected horizontal and vertical edges
       connecting valid pixels.
    """
    indices = np.full(valid.shape, -1, dtype=np.int32)
    indices[valid] = np.arange(valid.sum())

    horiz = np.stack(
        [indices[:, :-1], indices[:, 1:]], axis=-1
    ).reshape(-1, 2)

    verti = np.stack(
        [indices[:-1, :], indices[1:, :]], axis=-1
    ).reshape(-1, 2)

    edges = np.concatenate([horiz, verti], axis=0)
    edges = edges[(edges >= 0).all(axis=1)]

    return pmap[valid], edges

# smoke test
if __name__ == "__main__":
    from pathlib import Path

    for path in sorted(Path("data").glob("*.npz")):
        pmap, rgb, rays, valid = load_sample(path)
        nodes, edges = build_graph(pmap, valid)

        H, W = valid.shape
        N = int(valid.sum())
        E = (
            (valid[:, :-1] & valid[:, 1:]).sum()
            + (valid[:-1, :] & valid[1:, :]).sum()
        )

        assert pmap.shape == (H, W, 3)
        assert rgb.shape == (H, W, 3)
        assert rays.shape == (H, W, 3)
        assert nodes.shape == (N, 3)
        assert edges.shape == (E, 2)

        assert np.isfinite(nodes).all()
        assert (edges >= 0).all()
        assert (edges < N).all()

        print(f"{path.name}: {N} nodes, {E} edges — OK")