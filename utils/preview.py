import numpy as np
import matplotlib.pyplot as plt


def show_rgb_depth(path):
    with np.load(path) as sample:
        rgb = sample["rgb"]
        depth = sample["range_m"] * sample["rays"][..., 2]
        valid = sample["geometry_valid"] & np.isfinite(depth)

    vmin, vmax = np.percentile(depth[valid], [1, 99])

    cmap = plt.get_cmap("Spectral").copy()
    cmap.set_bad("black")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(rgb)
    axes[0].set_title("RGB image")

    im = axes[1].imshow(
        np.where(valid, depth, np.nan),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Ground-truth depth")
    fig.colorbar(im, ax=axes[1], label="Depth (m)", fraction=0.046)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()