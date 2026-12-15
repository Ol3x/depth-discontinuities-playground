# visualize.py

import json
import numpy as np
import polyscope as ps

from geometry import build_graph


def add_pancarte(name, center, width, height, text):
    """
    Args:
        name   : str
        center : (3,) float32
        width  : float
        height : float
        text   : str
    """
    x, y, z = center

    verts = np.array([
        [x - width / 2, x * 0 + y - height / 2, z],
        [x + width / 2, x * 0 + y - height / 2, z],
        [x + width / 2, x * 0 + y + height / 2, z],
        [x - width / 2, x * 0 + y + height / 2, z],
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2, 3],
    ], dtype=np.int32)

    mesh = ps.register_surface_mesh(
        name=name,
        vertices=verts,
        faces=faces,
        color=(1.0, 1.0, 1.0),
        edge_width=1.0,
        transparency=0.15,
        material="flat",
        enabled=True,
    )

    from PIL import Image, ImageDraw, ImageFont

    # Text texture.
    tex_h = 128
    tex_w = int(tex_h * width / height)

    image = Image.new("RGB", (tex_w, tex_h), "white")
    draw = ImageDraw.Draw(image)

    font_size = 80
    while True:
        font = ImageFont.load_default(size=font_size)
        if draw.textlength(text, font=font) <= 0.9 * tex_w:
            break
        font_size -= 2

    draw.text(
        (tex_w / 2, tex_h / 2),
        text,
        font=font,
        fill="black",
        anchor="mm",
    )

    texture = np.asarray(image, dtype=np.float32) / 255.0
    # texture: (tex_h, tex_w, 3)

    uv = np.array([
        [0, 1],
        [1, 1],
        [1, 0],
        [0, 0],
    ], dtype=np.float32)  # (4, 2)

    mesh.set_transparency(1.0)

    mesh.add_parameterization_quantity(
        "uv",
        uv,
        defined_on="vertices",
        enabled=False,
    )

    mesh.add_color_quantity(
        "text",
        texture,
        defined_on="texture",
        param_name="uv",
        image_origin="upper_left",
        enabled=True,
    )


def visualize(rows, row_labels, operator_name, low_power=False):
    """
    Args:
        low_power : bool, initially hide all images, point maps and graphs
        rows : list[list[tuple]]
            rows[r][c] = (
                dataset_name,
                pmap,
                rgb,
                rays,
                valid,
                horiz,
                verti,
            )

            dataset_name : str
            pmap         : (H, W, 3) float32
            rgb          : (H, W, 3) float32
            rays         : (H, W, 3) float32
            valid        : (H, W) bool
            horiz        : (H, W-1) bool or list of K such arrays
            verti        : (H-1, W) bool or list of K such arrays

        K : number of discontinuity operators

        row_labels : list[str]
        operator_name : str or list[str], one name per table

    H and W may differ between samples.
    True = discontinuity, False = continuity.
    """
    ps.set_verbosity(0)
    ps.set_navigation_style("first_person")
    ps.set_up_dir("neg_y_up")
    ps.set_front_dir("z_front")
    ps.init()
    ps.set_ground_plane_mode("none")

    colors = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float32)

    col_gap = 1.6
    extra_y = 1.4 * (len(row_labels) - 3)
    row_gap = 5.2 + extra_y
    max_cols = max(len(row) for row in rows)
    table_center_x = 0.5 * col_gap * (max_cols - 1)

    operator_names = (
        [operator_name] * len(rows)
        if isinstance(operator_name, str)
        else operator_name
    )

    assert len(operator_names) == len(rows)

    for r, row in enumerate(rows):
        y_offset = r * row_gap

        add_pancarte(
            name=f"operator_name/{r}",
            center=np.array([
                table_center_x, y_offset - 2.0, 0.0
            ], dtype=np.float32),
            width=1.8,
            height=0.3,
            text=operator_names[r],
        )

        row_offsets = [-1.1, 0.0] + [
            1.4 * (k + 1) for k in range(len(row_labels) - 2)
        ]

        for j, dy in enumerate(row_offsets):
            add_pancarte(
                name=f"row_label/{r}/{j}",
                center=np.array(
                    [-1.25, y_offset + dy, 0.0],
                    dtype=np.float32,
                ),
                width=1.2,
                height=0.25,
                text=row_labels[j],
            )

        for c, (dataset_name, pmap, rgb, rays, valid, horiz, verti) in enumerate(row):
            dataset_name = f"{r}/{dataset_name}"
            x_offset = c * col_gap

            nodes, edges = build_graph(pmap, valid)

            center = (nodes.min(axis=0) + nodes.max(axis=0)) / 2
            scale = max(float(np.ptp(nodes, axis=0).max()), 1e-8)

            nodes = (nodes - center) / scale
            nodes[:, 0] += x_offset
            nodes[:, 1] += y_offset

            ps.register_point_cloud(
                name=f"{dataset_name}/point map",
                points=nodes,
                radius=0.00005,
                point_render_mode="quad",
                enabled=not low_power,
            ).add_color_quantity(
                name="rgb",
                values=rgb[valid],
                enabled=True,
            )

            horiz_valid = valid[:, :-1] & valid[:, 1:]
            verti_valid = valid[:-1, :] & valid[1:, :]

            horiz_list = horiz if isinstance(horiz, list) else [horiz]
            verti_list = verti if isinstance(verti, list) else [verti]

            assert len(horiz_list) == len(verti_list) == len(row_labels) - 2

            for k, (h, v) in enumerate(zip(horiz_list, verti_list)):
                method = row_labels[k + 2]

                labels = np.concatenate([
                    h[horiz_valid],
                    v[verti_valid],
                ])  # (E,)

                graph_nodes = nodes.copy()  # (N, 3)
                graph_nodes[:, 1] += 1.4 * (k + 1)

                for name, mask, color, enabled in [
                    ("continuity", ~labels, (0.0, 1.0, 0.0), True),
                    ("discontinuity", labels, (1.0, 0.0, 0.0), False),
                ]:
                    sub_edges = edges[mask]  # (Es, 2)

                    if len(sub_edges) == 0:
                        continue

                    indices, inverse = np.unique(
                        sub_edges.reshape(-1),
                        return_inverse=True,
                    )

                    sub_nodes = graph_nodes[indices]  # (Ns, 3)
                    sub_edges = inverse.reshape(-1, 2)  # (Es, 2)

                    ps.register_curve_network(
                        name=f"{dataset_name}/{method}/{name}",
                        nodes=sub_nodes,
                        edges=sub_edges,
                        radius=0.00001,
                        color=color,
                        enabled=enabled and not low_power,
                    )

            frame_z = 0.3 * scale

            corner_rays = np.stack([
                rays[0, 0],
                rays[0, -1],
                rays[-1, -1],
                rays[-1, 0],
            ])  # (4, 3)

            frame_pts = (
                corner_rays / corner_rays[:, 2:3] * frame_z
            )  # (4, 3)

            cam_verts = np.concatenate([
                np.zeros((1, 3), dtype=np.float32),
                frame_pts.astype(np.float32),
            ], axis=0)  # (5, 3)

            cam_verts = (cam_verts - center) / scale
            cam_verts[:, 0] += x_offset
            cam_verts[:, 1] += y_offset

            cam_faces = np.array([
                [0, 1, 2],
                [0, 2, 3],
                [0, 3, 4],
                [0, 4, 1],
            ], dtype=np.int32)  # (4, 3)

            ps.register_surface_mesh(
                name=f"{dataset_name}/cam frame",
                vertices=cam_verts,
                faces=cam_faces,
                enabled=False,
                color=np.array([229, 174, 21]) / 255.0,
                edge_width=1.0,
                transparency=0.75,
            )

            H, W = rgb.shape[:2]
            image_width = 0.9
            image_height = image_width * H / W

            image_bottom = y_offset - 0.80
            image_top = image_bottom - image_height
            image_z = nodes[:, 2].min()

            image_verts = np.array([
                [x_offset - image_width / 2, image_top, image_z],
                [x_offset + image_width / 2, image_top, image_z],
                [x_offset + image_width / 2, image_bottom, image_z],
                [x_offset - image_width / 2, image_bottom, image_z],
            ], dtype=np.float32)  # (4, 3)

            image_faces = np.array([
                [0, 1, 2, 3],
            ], dtype=np.int32)

            image_uv = np.array([
                [0, 1],
                [1, 1],
                [1, 0],
                [0, 0],
            ], dtype=np.float32)

            image_mesh = ps.register_surface_mesh(
                name=f"{dataset_name}/image",
                vertices=image_verts,
                faces=image_faces,
                enabled=not low_power,
                material="flat",
                edge_width=0.0,
            )

            image_mesh.add_parameterization_quantity(
                "uv",
                image_uv,
                defined_on="vertices",
                enabled=False,
            )

            image_mesh.add_color_quantity(
                "rgb",
                rgb,
                defined_on="texture",
                param_name="uv",
                image_origin="upper_left",
                enabled=True,
            )

            add_pancarte(
                name=f"dataset_label/{r}/{c}",
                center=np.array([x_offset, y_offset + 2.15 + extra_y, 0.0], dtype=np.float32),
                width=0.9,
                height=0.22,
                text=dataset_name.split("/")[-1],
            )

            if c < len(row) - 1:
                sep_x = x_offset + 0.5 * col_gap

                ps.register_surface_mesh(
                    name=f"col_separator/{r}/{c}",
                    vertices=np.array([
                        [sep_x - 0.06, y_offset - 1.55, -0.02],
                        [sep_x + 0.06, y_offset - 1.55, -0.02],
                        [sep_x + 0.06, y_offset + 2.35 + extra_y, -0.02],
                        [sep_x - 0.06, y_offset + 2.35 + extra_y, -0.02],
                    ], dtype=np.float32),
                    faces=np.array([[0, 1, 2, 3]], dtype=np.int32),
                    color=(0.92, 0.92, 0.92),
                    edge_width=1.0,
                    transparency=0.35,
                    material="flat",
                    enabled=True,
                )

    target = np.array([
        table_center_x,
        0.5 * row_gap * (len(rows) - 1) + 0.5 * extra_y,
        0.0,
    ])

    distance = max(
        2.5 + 0.5 * max_cols,
        1.3 * row_gap * len(rows),
    )

    camera = target - np.array([0, 0, distance])

    ps.look_at_dir(camera, target, (0.0, -1.0, 0.0))

    view = json.loads(ps.get_view_as_json())
    view["nearClip"] = 0.00001
    view["farClip"] = 10000.0
    ps.set_view_from_json(json.dumps(view))

    ps.show()