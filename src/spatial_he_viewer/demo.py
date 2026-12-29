"""Generate a small, deterministic illustration entirely in memory."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def synthetic_demo(seed=17):
    """Return AnnData and sample-keyed RGB arrays at 0.5 microns per pixel."""
    rng = np.random.default_rng(seed)
    frames, images, positions = [], {}, []
    for sample in ("Demo A", "Demo B"):
        labels = np.repeat(["Tumor A", "Tumor B", "CD4 T", "CD8 T", "Treg", "NK", "Stroma"],
                           [190, 160, 80, 85, 38, 35, 140])
        xy = rng.uniform(15, 485, (len(labels), 2))
        # Place two immune-rich regions in different parts of each field.
        for names, center in [(("CD4 T", "Treg"), (155, 185)), (("CD8 T", "NK"), (340, 310))]:
            mask = np.isin(labels, names) & (rng.random(len(labels)) < 0.8)
            xy[mask] = rng.normal(center, 40, (mask.sum(), 2)).clip(15, 485)
        positions.append(xy)
        frames.append(pd.DataFrame({"sample": sample, "cell_type": labels},
                                   index=[f"{sample[-1]}-{i:04d}" for i in range(len(labels))]))
        tissue = gaussian_filter(rng.normal(size=(1000, 1000)), 18)
        rgb = np.array([246, 202, 213]) + (tissue / tissue.std())[..., None] * [5, 17, 11]
        yy, xx = np.mgrid[-22:23, -22:23]
        for (x, y), label in zip(np.rint(xy * 2).astype(int), labels):
            angle = rng.uniform(0, np.pi)
            u = xx * np.cos(angle) + yy * np.sin(angle)
            v = yy * np.cos(angle) - xx * np.sin(angle)
            scale = 10 if label.startswith("Tumor") else 6
            r2 = (u / scale) ** 2 + (v / (scale * rng.uniform(.55, 1))) ** 2
            patch = rgb[y-22:y+23, x-22:x+23]
            patch -= np.exp(-r2[..., None] / 3) * [14, 45, 20]
            nucleus = 1 / (1 + np.exp(np.minimum(6 * (r2 - 1), 50)))
            patch[:] += nucleus[..., None] * (np.array([93, 54, 130]) - patch)
        rgb += rng.normal(0, 5, rgb.shape)
        images[sample] = rgb.clip(0, 255).astype(np.uint8)
    return ad.AnnData(obs=pd.concat(frames), obsm={"spatial": np.vstack(positions)}), images
