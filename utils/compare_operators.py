# compare_operators.py

from pathlib import Path
from functools import partial

from geometry import load_sample
from visualize import visualize
from operators import (
    edge_length,
    radial_derivative,
    radial_laplacian,
)


if __name__ == "__main__":
    operators = {
        "edge_length": partial(edge_length, threshold=0.02),
        "radial_derivative": partial(radial_derivative, threshold=0.02),
        "radial_laplacian": partial(radial_laplacian, threshold=0.02),
    }

    samples = [
        (path.stem, *load_sample(path))
        for path in sorted(Path("data").glob("*.npz"))
    ]

    row = []

    for name, pmap, rgb, rays, valid in samples:
        horiz_list = []
        verti_list = []

        for operator_fn in operators.values():
            horiz, verti = operator_fn(pmap)
            horiz_list.append(horiz)
            verti_list.append(verti)

        row.append(
            (name, pmap, rgb, rays, valid, horiz_list, verti_list)
        )

    visualize(
        rows=[row],
        row_labels=["image", "point map", *operators.keys()],
        operator_name="Operator comparison",
    )