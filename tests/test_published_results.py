"""Check published CSVs without MATLAB. Run python -m unittest discover -s tests."""

import csv
import unittest
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


class PublishedResults(unittest.TestCase):
    def read_table(self, filename, header, expected_keys):
        rows = {}
        with (DATA / filename).open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            self.assertEqual(next(reader), header.split(","))
            for line, fields in enumerate(reader, 2):
                if not fields:
                    continue
                where = f"{filename} line {line}"
                self.assertEqual(len(fields), len(header.split(",")), where)
                key = int(fields[0])
                self.assertNotIn(key, rows, where)
                values = tuple(map(Decimal, fields[1:]))
                self.assertTrue(all(x.is_finite() for x in values), where)
                rows[key] = values
        self.assertEqual(set(rows), set(expected_keys), filename)
        return rows

    def test_snr_comparison(self):
        rows = self.read_table(
            "table1_nmse_vs_snr.csv", "snr,LS,LMMSE,DNN,CNN,Autoencoder,ChannelNet",
            [0, 10, 20, 30],
        )
        for snr, (ls, lmmse, *models) in rows.items():
            for name, error in zip(("DNN", "CNN", "Autoencoder", "ChannelNet"), models):
                with self.subTest(snr=snr, model=name):
                    # Lower NMSE is better. Only the 0 dB row improves on LS.
                    self.assertGreaterEqual(error, lmmse)
                    self.assertEqual(error < ls, snr == 0)

    def test_transfer_gaps(self):
        sizes = [100, 250, 500, 1000, 1400]
        means = self.read_table(
            "table2_transfer_vs_scratch.csv", "ntrain,tf_mean,tf_std,sc_mean,sc_std",
            sizes,
        )
        gaps = self.read_table("table3_gap_fwd_rev.csv", "ntrain,fwd,rev", sizes)
        for size, (transfer, tf_std, scratch, sc_std) in means.items():
            with self.subTest(ntrain=size):
                self.assertGreaterEqual(min(tf_std, sc_std), 0)
                forward, reverse = gaps[size]
                # Two means and their difference are independently rounded
                # to hundredths of a dB. Each can contribute 0.005 dB.
                self.assertAlmostEqual(transfer - scratch, forward, delta=Decimal("0.015"))
                self.assertLess(forward, 0)
                self.assertLess(reverse, 0)


if __name__ == "__main__":
    unittest.main()
