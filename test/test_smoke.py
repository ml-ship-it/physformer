import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from osgeo import gdal, osr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from physformer.data import GeoRaster, build_dataloaders  # type: ignore[reportMissingImports]
from physformer.engine import PhysFormerTrainer  # type: ignore[reportMissingImports]
from physformer.models import build_model  # type: ignore[reportMissingImports]


def write_test_geotiff(path: Path, array: np.ndarray) -> None:
    bands, height, width = array.shape
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(str(path), width, height, bands, gdal.GDT_Float32)
    dataset.SetGeoTransform((100.0, 1.0, 0.0, 200.0, 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32649)
    dataset.SetProjection(srs.ExportToWkt())
    for band_idx in range(bands):
        dataset.GetRasterBand(band_idx + 1).WriteArray(array[band_idx])
    dataset.FlushCache()
    dataset = None


class PhysFormerReleaseSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.work_dir = Path(self.temp_dir.name)
        self.tif_path = self.work_dir / "scene_01.tif"
        self.csv_path = self.work_dir / "points.csv"
        self.output_dir = self.work_dir / "outputs"

        raster = np.stack([
            np.linspace(0, 1000, 32 * 32, dtype=np.float32).reshape(32, 32),
            np.linspace(500, 1500, 32 * 32, dtype=np.float32).reshape(32, 32),
        ])
        write_test_geotiff(self.tif_path, raster)

        rows = []
        for idx in range(12):
            col = 10 + idx
            row = 10 + idx
            rows.append(
                {
                    "Depth": float(idx + 1),
                    "X_3N": 100.0 + col,
                    "Y_3N": 200.0 - row,
                }
            )
        pd.DataFrame(rows).to_csv(self.csv_path, index=False)

        self.config = {
            "seed": 42,
            "device": "cpu",
            "mixed_precision": False,
            "output_dir": str(self.output_dir),
            "data": {
                "csv_path": str(self.csv_path),
                "tiff_paths": [str(self.tif_path)],
                "columns": {"depth": "Depth", "proj_x": "X_3N", "proj_y": "Y_3N"},
                "num_bands": 2,
                "base_span": 7,
                "scale_factors": [1, 2],
                "split": [0.5, 0.25, 0.25],
                "batch_size": 2,
                "workers": 0,
            },
            "model": {
                "embed_dim": 8,
                "depths": [1, 1, 1, 1],
                "num_heads": [1, 2, 4, 8],
                "local_stages": [False, False, False, False],
                "downsamples": [True, True, True, False],
                "patch_mode": "overlapping",
                "merging_mode": "conv3_2",
                "use_stage_cpe": False,
                "use_block_cpe": True,
            },
            "optimizer": {
                "lr": 1e-3,
                "betas": [0.9, 0.999],
                "weight_decay": 0.0,
                "min_lr": 1e-5,
            },
            "train": {
                "num_epochs": 1,
                "warmup_epochs": 0,
                "patience": 1,
                "grad_clip": 1.0,
                "log_loss_alpha": 0.5,
            },
            "evaluation": {},
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_georaster_coordinate_roundtrip(self):
        raster = GeoRaster(str(self.tif_path))
        row, col = raster.projected_to_pixel([112.0], [188.0])[0]
        self.assertAlmostEqual(row, 12.0)
        self.assertAlmostEqual(col, 12.0)
        x, y = raster.pixel_to_projected(12, 12)
        self.assertAlmostEqual(x, 112.0)
        self.assertAlmostEqual(y, 188.0)

    def test_build_dataloaders_and_model_forward(self):
        dataloaders = build_dataloaders(self.config)
        self.assertEqual(set(dataloaders.keys()), {"train", "val", "test"})

        batch = next(iter(dataloaders["train"]))
        self.assertEqual(tuple(batch["image"].shape[1:]), (4, 15, 15))
        self.assertEqual(tuple(batch["depth"].shape[1:]), (1,))

        model = build_model(self.config)
        outputs = model(batch["image"])
        self.assertEqual(set(outputs.keys()), {"depth", "g", "rdp", "rb"})
        self.assertEqual(tuple(outputs["depth"].shape), (2, 1))
        self.assertTrue(torch.isfinite(outputs["depth"]).all())

    def test_trainer_fit_and_evaluate(self):
        dataloaders = build_dataloaders(self.config)
        model = build_model(self.config)
        trainer = PhysFormerTrainer(model=model, dataloaders=dataloaders, config=self.config, device=torch.device("cpu"))

        history = trainer.fit()
        metrics = trainer.evaluate(split="test")

        self.assertEqual(len(history), 1)
        self.assertIn("rmse", metrics)
        self.assertIn("phys_loss", metrics)
        self.assertTrue((self.output_dir / "checkpoints" / "best.pth").exists())
        self.assertTrue((self.output_dir / "logs" / "test_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
