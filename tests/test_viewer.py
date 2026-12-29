import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile

from spatial_he_viewer import SpatialHEViewer, synthetic_demo


@pytest.fixture(scope="module")
def demo():
    data, images = synthetic_demo()
    viewer = SpatialHEViewer(data, images, sample_key="sample", microns_per_pixel=.5,
                             target_types=["Tumor A", "Tumor B", "Absent"],
                             neighbor_types=["CD4 T", "CD8 T", "Treg", "NK"])
    return data, viewer


def test_rank_and_plot(demo):
    data, viewer = demo
    xy = data.obsm["spatial"]
    for radius in [1, 30, 85, 200]:
        table = viewer.rank("Demo A", "Tumor A", radius, "NK")
        assert table.NK.is_monotonic_decreasing
        cell = table.index[0]
        d = np.linalg.norm(xy - xy[data.obs_names.get_loc(cell)], axis=1)
        local = data.obs[(data.obs["sample"] == "Demo A") & (d <= radius)]
        fig, counts = viewer.plot(cell, radius)
        assert fig.axes[0].patches[0].radius == radius
        for name, marks in zip(viewer.neighbors, fig.axes[0].collections, strict=True):
            expected = (local.cell_type == name).sum()
            assert expected == table.at[cell, name] == counts[name] == len(marks.get_offsets())


def test_widget_changes(demo):
    _, viewer = demo
    panel = viewer.show()
    filters, sort, page, _, cells, status, image = panel.children
    sample, target = filters.children
    order, slider = sort.children
    page.value = 2
    order.value = "CD8 T"
    slider.value = 65
    assert page.value == 1 and cells.value == viewer.rank("Demo A", "Tumor A", 65, "CD8 T").index[0]
    before = bytes(image.value)
    cells.index = 1
    assert image.value and bytes(image.value) != before and "65 µm" in status.value
    target.value = "Absent"
    assert cells.value is None and not image.value
    sample.value = "Demo B"
    target.value = "Tumor B"
    assert cells.value.startswith("B-") and image.value


def test_tiff_boundary_and_self_exclusion(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    path = tmp_path / "tissue.ome.tiff"
    tifffile.imwrite(path, rgb, photometric="rgb", tile=(32, 32))
    data = ad.AnnData(obs=pd.DataFrame({"cell_type": ["A", "A", "B"]}, index=["x", "y", "z"]),
                      obsm={"spatial": np.array([[10, 10], [10, 10], [13, 14]])})
    viewer = SpatialHEViewer(data, path, microns_per_pixel=.5, target_types=["A"],
                             neighbor_types=["A", "B"])
    assert viewer.rank("Sample", "A", 5).total.tolist() == [2, 2]
    assert viewer.rank("Sample", "A", 4).total.tolist() == [1, 1]
    fig, counts = viewer.plot("x", 5, 12)
    assert counts.tolist() == [1, 1]
    np.testing.assert_array_equal(fig.axes[0].images[0].get_array(), rgb[8:32, 8:32])
