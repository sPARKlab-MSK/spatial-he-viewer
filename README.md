# spatial-he-viewer

Find cells with many neighbors of a chosen type, then inspect their location on a registered H&E image in Jupyter. The viewer takes an AnnData object and RGB images. It uses cell annotations and coordinates, so the expression matrix can stay on disk.

![JupyterLab viewer showing Demo B tumor cells ranked by NK count and a 30 µm circle around cell B-0239](docs/images/synthetic-viewer.png)

*Screenshot from the [synthetic demo](examples/synthetic_demo.ipynb). Cell B-0239 ranks first among 160 Tumor B cells in Demo B by NK count. Within 30 µm, green squares mark 9 NK cells and orange triangles mark 8 CD8 T cells.*

## Try it with synthetic tissue

Use Python 3.12 and run these commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python -m jupyterlab examples/synthetic_demo.ipynb
```

In JupyterLab, choose the Python kernel from this environment and select **Run → Run All Cells**. The [example notebook](examples/synthetic_demo.ipynb) generates two specimens, 1,456 cell centers and two stylized tissue images locally from a fixed seed. All inputs are synthetic. No slide downloads or credentials are needed.

1. Choose **Demo B** and **Tumor B**.
2. Set **Rank by** to **NK**. Move **Radius (µm)** from 30 to 75 and release it. The list returns to the first page and opens the highest-ranked cell.
3. Select a different row. The cyan cross marks its center. The circle marks the search radius. Each legend count corresponds to the colored markers inside the circle.
4. Use **Page** to browse groups of 50. The notebook also shows how to retrieve the full ranking as a DataFrame.

## Minimal example

```python
from spatial_he_viewer import SpatialHEViewer, synthetic_demo

adata, images = synthetic_demo()
viewer = SpatialHEViewer(
    adata,
    image_path=images,
    microns_per_pixel=0.5,
    sample_key="sample",
    annotation_key="cell_type",
    spatial_key="spatial",
    target_types=["Tumor A", "Tumor B"],
    neighbor_types=["CD4 T", "CD8 T", "Treg", "NK"],
)
panel = viewer.show()
```

For a reproducible figure, specify the same radius in both calls. This works in a Python script as well.

```python
ranked = viewer.rank("Demo B", "Tumor B", radius=45, by="NK")
fig, counts = viewer.plot(ranked.index[0], radius=45, field_um=150)
fig.savefig("neighborhood.png", dpi=160)
```

## Connect your own data

Use images already registered to the spatial coordinates. Check a known landmark before interpreting an overlay. The viewer assumes a shared origin and orientation and applies only a scale conversion.

| Input | Expected format |
| --- | --- |
| Cell IDs | Unique `adata.obs_names` across the entire object |
| Annotations | A column of cell type labels in `adata.obs`. Match the spelling and case in the two type lists. |
| Coordinates | `adata.obsm[spatial_key]` with shape `(n_cells, 2)` in µm. The origin is the top left, x increases rightward and y increases downward. |
| Images | RGB uint8 arrays shaped `(height, width, 3)` or paths to RGB TIFF / OME-TIFF files. The reader uses series 0, level 0, top-left orientation. Tiled images allow efficient region reads. |
| Scale | Positive µm per pixel, equal on both axes. Use a single number or a dictionary keyed by sample. |
| Samples | For multiple samples, provide a sample column and an image dictionary keyed by its values. Each sample must represent one coordinate system. |

For a single registered slide, omit `sample_key`. Its name in `rank()` is `"Sample"`. Replace the example filenames, labels and scale with values from your data.

```python
import anndata as ad
from spatial_he_viewer import SpatialHEViewer

adata = ad.read_h5ad("cells.h5ad", backed="r")
viewer = SpatialHEViewer(
    adata,
    image_path="slide.ome.tiff",
    microns_per_pixel=0.25,
    annotation_key="cell_type",
    target_types=["Epithelial"],
    neighbor_types=["T cell", "B cell"],
)
panel = viewer.show()
```

For multiple slides, pass `sample_key="sample"`, `image_path={"A": "a.tif", "B": "b.tif"}` and, if needed, `microns_per_pixel={"A": 0.25, "B": 0.5}`. If coordinates are in pixels, multiply each sample's coordinates by its own µm per pixel before creating the viewer.

## How the ranking works

- Counts use Euclidean center-to-center distances within each sample, including the radius boundary. Each target excludes itself. Other cells at the same coordinates still count.
- **Total** sums only the selected neighbor types. The list sorts by descending count and breaks ties by cell ID. Cells with zero neighbors are retained.
- The slider spans 1–200 µm. The image window grows to fit larger circles. Near a slide edge the blank margin is outside the image. Counts use observed cells and have no edge correction.
- Each row describes one target cell. Several targets may share a neighbor. Counts describe spatial proximity and depend on local cell density.
- Recreate the viewer after editing annotations or coordinates. The viewer caches the most recent neighborhood counts.

## Development

```sh
python -m pip install -e '.[demo,test]'
python -m pytest -q
```

The tests cover radius changes, sample isolation, ranking, widget selection, missing target types, coincident cells and tiled TIFF crops. The notebook is stored with outputs cleared. Widgets require a running kernel.

## License

Distributed under the [MIT License](LICENSE).
