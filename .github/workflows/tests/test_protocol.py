"""Проверки независимости партий и обработки демонстрационных входов."""
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from coffee_ftir.data import read_spectrum, read_workbook
from coffee_ftir.experiment import group_split, predict_file

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_workbook(ROOT / "data/Dataset_Raw.xlsx")

    def test_paired_spectra_stay_together(self):
        observations = self.data.observations
        split, folds = group_split(observations)
        test_lots = set(split.loc[split.set == "holdout", "lot"])
        development_lots = set(split.loc[split.set == "development", "lot"])
        checked_lots = set()
        self.assertEqual(len(test_lots), 20)
        self.assertEqual(len(development_lots), 30)
        self.assertTrue(test_lots.isdisjoint(development_lots))
        for fit, check in folds:
            fit_lots = set(observations.loc[fit, "lot"])
            check_lots = set(observations.loc[check, "lot"])
            self.assertEqual((len(fit_lots), len(check_lots)), (20, 10))
            self.assertEqual((fit.sum(), check.sum()), (40, 20))
            self.assertTrue(fit_lots.isdisjoint(check_lots))
            self.assertTrue(test_lots.isdisjoint(fit_lots | check_lots))
            self.assertTrue(checked_lots.isdisjoint(check_lots))
            self.assertEqual(observations.loc[check, "target"].value_counts().to_dict(), {0: 10, 1: 10})
            checked_lots.update(check_lots)
        self.assertEqual(checked_lots, development_lots)

    def test_published_model_accepts_holdout_measurement(self):
        result = predict_file(ROOT / "results/coffee_ftir.joblib", ROOT / "examples/heldout_spectrum.csv")
        self.assertEqual(result["prediction"], "defect")

    def test_csv_validation_handles_direction_and_missing_values(self):
        original = ROOT / "examples/heldout_spectrum.csv"
        axis = self.data.axis
        self.assertEqual(read_spectrum(original, axis).shape, (1, 900))
        with self.assertRaisesRegex(ValueError, "intensity"):
            read_spectrum(ROOT / "examples/missing_intensity.csv", axis)
        with TemporaryDirectory() as folder:
            alternative = Path(folder) / "spectrum.csv"
            source = pd.read_csv(original)
            source.iloc[::-1].to_csv(alternative, index=False)
            np.testing.assert_array_equal(read_spectrum(alternative, axis), read_spectrum(original, axis))
            source.loc[899, "wavenumber_cm1"] += 1
            source.to_csv(alternative, index=False)
            with self.assertRaisesRegex(ValueError, "Сетка волновых чисел"):
                read_spectrum(alternative, axis)


if __name__ == "__main__":
    unittest.main()
