"""Rank cells in physical space and render selected fields of view."""

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path

import ipywidgets as widgets
import numpy as np
import pandas as pd
import tifffile
from IPython.display import display
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from scipy.spatial import cKDTree


def read_window(image, center, half_width):
    """Read an RGB region without decoding a whole tiled slide."""
    if isinstance(image, np.ndarray):
        shape = image.shape
    else:
        with tifffile.TiffFile(image) as slide:
            level = slide.series[0].levels[0]
            shape = level.shape
            page = level.pages[0]
            if page.tags.valueof("Orientation", 1) != 1:
                raise ValueError("Expected top-left TIFF orientation.")
            block_h = page.tilelength or page.rowsperstrip
            block_w = page.tilewidth or page.imagewidth
    if len(shape) != 3 or shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    bounds = np.array(shape[:2][::-1])
    if np.any(center < 0) or np.any(center >= bounds):
        raise ValueError("Cell is outside the image. Check registration and pixel size.")
    left, top = np.maximum(np.floor(center - half_width), 0).astype(int)
    right, bottom = np.minimum(np.ceil(center + half_width), bounds).astype(int)
    region = np.s_[top:bottom, left:right, :]
    if isinstance(image, np.ndarray):
        patch = image[region]
    else:
        # Whole blocks avoid unsupported partial byte reads on uncompressed TIFFs.
        y0, x0 = top // block_h * block_h, left // block_w * block_w
        y1 = min(shape[0], ((bottom + block_h - 1) // block_h) * block_h)
        x1 = min(shape[1], ((right + block_w - 1) // block_w) * block_w)
        blocks = tifffile.imread(image, series=0, level=0, selection=np.s_[y0:y1, x0:x1, :])
        patch = blocks[top-y0:bottom-y0, left-x0:right-x0]
    if patch.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB intensities.")
    return patch, np.array([left, right, bottom, top])


class SpatialHEViewer:
    """Use AnnData coordinates in µm, measured right and down from the image origin."""

    def __init__(self, adata, image_path, *, microns_per_pixel, target_types, neighbor_types,
                 annotation_key="cell_type", sample_key=None, spatial_key="spatial"):
        if isinstance(target_types, str) or isinstance(neighbor_types, str):
            raise TypeError("Pass lists of labels, including for a single type.")
        self.targets = tuple(target_types)
        self.neighbors = tuple(neighbor_types)
        if not self.targets or not self.neighbors or len(set(self.neighbors)) != len(self.neighbors):
            raise ValueError("Provide target types and distinct neighbor types.")
        if "total" in self.neighbors or "cell_id" in self.neighbors:
            raise ValueError("The names total and cell_id are reserved.")
        self.xy = np.asarray(adata.obsm[spatial_key], dtype=float)
        if self.xy.shape != (adata.n_obs, 2) or not np.isfinite(self.xy).all():
            raise ValueError("Expected finite x, y coordinates for each cell.")
        self.labels = adata.obs[annotation_key].astype(object).fillna("")
        self.sample_ids = (adata.obs[sample_key].to_numpy() if sample_key is not None
                           else np.full(adata.n_obs, "Sample"))
        self.ids = adata.obs_names
        if not self.ids.is_unique or not adata.n_obs:
            raise ValueError("Supply nonempty AnnData with unique observation names.")
        if sample_key is None:
            self.groups = {"Sample": np.arange(adata.n_obs)}
        else:
            if adata.obs[sample_key].isna().any():
                raise ValueError("Missing sample identifiers.")
            self.groups = adata.obs.groupby(sample_key, observed=True).indices
        if len(self.groups) > 1 and not isinstance(image_path, Mapping):
            raise ValueError("Provide a separate image mapping for multiple samples.")
        self.images = {}
        self.spacing = {}
        for key in self.groups:
            source = image_path[key] if isinstance(image_path, Mapping) else image_path
            self.images[key] = source if isinstance(source, np.ndarray) else Path(source)
            mpp = microns_per_pixel[key] if isinstance(microns_per_pixel, Mapping) else microns_per_pixel
            if not np.isfinite(mpp) or mpp <= 0:
                raise ValueError("Pixel size must be positive and finite.")
            self.spacing[key] = float(mpp)
        self._cache_key = None

    def rank(self, sample, target, radius=30, by="total"):
        """Return counts per target cell, sorted by descending count then ID."""
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Radius must be positive and finite.")
        if target not in self.targets or by not in ("total", *self.neighbors):
            raise ValueError("Unknown target or ranking criterion.")
        key = (sample, target, radius)
        if self._cache_key != key:
            rows = self.groups[sample]
            labels = self.labels.iloc[rows].to_numpy()
            centers = rows[labels == target]
            table = pd.DataFrame(index=self.ids[centers].rename("cell_id"))
            for name in self.neighbors:
                tree = cKDTree(self.xy[rows[labels == name]])
                counts = tree.query_ball_point(self.xy[centers], radius, return_length=True)
                table[name] = counts - int(name == target)
            table["total"] = table.sum(axis=1)
            self._counts = table
            self._cache_key = key
        return self._counts.sort_values([by, "cell_id"], ascending=[False, True])

    def plot(self, cell_id, radius=30, field_um=120):
        """Return a Matplotlib figure and a Series of neighbor counts."""
        if not np.isfinite([radius, field_um]).all() or min(radius, field_um) <= 0:
            raise ValueError("Radius and field width must be positive and finite.")
        index = self.ids.get_loc(cell_id)
        sample = self.sample_ids[index]
        rows = self.groups[sample]
        center = self.xy[index]
        delta = self.xy[rows] - center
        nearby = rows[(np.hypot(*delta.T) <= radius) & (rows != index)]
        mpp = self.spacing[sample]
        half = max(field_um / 2, radius * 1.08)
        patch, extent = read_window(self.images[sample], center / mpp, half / mpp)
        fig = Figure(figsize=(8, 5.5), layout="constrained")
        ax = fig.subplots()
        ax.imshow(patch, extent=extent * mpp, origin="upper")
        ax.plot(*center, "+", ms=13, mew=2, color="cyan", label="Selected cell", zorder=5)
        ax.add_patch(Circle(center, radius, fill=False, color="cyan", lw=1.4))
        counts = {}
        colors = ["#0072b2", "#e69f00", "#cc79a7", "#009e73", "#d55e00", "#f0e442"]
        labels = self.labels.iloc[nearby].to_numpy()
        for i, name in enumerate(self.neighbors):
            points = self.xy[nearby[labels == name]]
            counts[name] = len(points)
            ax.scatter(*points.T, s=42, marker="o^DsPX"[i % 6], color=colors[i % 6],
                       linewidth=.8, edgecolor="black", label=f"{name} ({len(points)})")
        x, y = center
        ax.set(xlim=(x-half, x+half), ylim=(y+half, y-half), xlabel="x (µm)", ylabel="y (µm)",
               title=f"{sample} · {cell_id} · {self.labels.iloc[index]}")
        ax.legend(title=f"{sum(counts.values())} within {radius:g} µm", frameon=False,
                  loc="center left", bbox_to_anchor=(1, .5))
        return fig, pd.Series(counts, name=cell_id)

    def show(self):
        """Display the browser in a live Jupyter kernel."""
        sample = widgets.Dropdown(options=list(self.groups), description="Sample")
        target = widgets.Dropdown(options=self.targets, description="Target")
        order = widgets.Dropdown(options=[("Total", "total"), *[(n, n) for n in self.neighbors]],
                                 description="Rank by")
        radius = widgets.IntSlider(value=30, min=1, max=200, description="Radius (µm)",
                                   continuous_update=False)
        page = widgets.BoundedIntText(min=1, max=1, value=1, description="Page")
        cells = widgets.Select(rows=8, layout=widgets.Layout(width="100%"))
        summary = widgets.Label()
        status = widgets.Label()
        image = widgets.Image(format="png", layout=widgets.Layout(width="100%", max_width="820px"))
        size = 50
        ranked = None

        def render(change=None):
            image.value = b""
            image.layout.display = "none"
            status.value = ""
            if cells.value is None:
                return
            try:
                fig, counts = self.plot(cells.value, radius.value)
                with BytesIO() as buffer:
                    fig.savefig(buffer, format="png", dpi=110)
                    image.value = buffer.getvalue()
                image.layout.display = ""
                status.value = f"{cells.value} · {counts.sum()} neighbors within {radius.value} µm"
            except (OSError, ValueError, KeyError, IndexError) as error:
                status.value = str(error)

        def browse(change=None):
            start = (page.value - 1) * size
            options = []
            for rank, (cell, row) in enumerate(ranked.iloc[start:start+size].iterrows(), start+1):
                detail = " · ".join(f"{name} {row[name]}" for name in self.neighbors)
                options.append((f"#{rank}   {cell}   |   Total {row['total']}   |   {detail}", cell))
            cells.unobserve(render, names="value")
            try:
                cells.options = options
                cells.index = 0 if options else None
            finally:
                cells.observe(render, names="value")
            summary.value = (f"{len(ranked):,} cells · page {page.value} of {page.max}"
                             if options else "No matching cells in this sample.")
            render()

        def refresh(change=None):
            nonlocal ranked
            ranked = self.rank(sample.value, target.value, radius.value, order.value)
            page.unobserve(browse, names="value")
            try:
                page.max = max(1, (len(ranked) + size - 1) // size)
                page.value = 1
                page.disabled = page.max == 1
            finally:
                page.observe(browse, names="value")
            browse()

        cells.observe(render, names="value")
        page.observe(browse, names="value")
        for picker in (sample, target, order, radius):
            picker.observe(refresh, names="value")
        refresh()
        panel = widgets.VBox([widgets.HBox([sample, target]), widgets.HBox([order, radius]),
                              page, summary, cells, status, image])
        display(panel)
        return panel
