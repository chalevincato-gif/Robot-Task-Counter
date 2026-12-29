import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.events import decode, grid
from src.scoring import matching, metrics
from src.dataset import eligible, labels, read_manifest
from examples.make_synthetic_data import generate

class TestEvents(unittest.TestCase):
    def test_contiguous(self):
        starts, centers = grid(np.arange(30)/10)
        np.testing.assert_array_equal(starts,[0,5,10])
        np.testing.assert_allclose(centers,[.95,1.45,1.95])
    def test_gap_is_not_bridged(self):
        t=np.delete(np.arange(60)/10,25)
        starts,_=grid(t)
        for start in starts:
            np.testing.assert_allclose(np.diff(t[start:start+20]),.1)
    def test_invalid_times(self):
        with self.assertRaises(ValueError):
            grid(np.zeros(30))
    def test_merge_and_suppress(self):
        line=[(0,.98),(.5,.99),(1,.97),(2,.96),(5,.99)]
        self.assertEqual(decode(line),[.5,5])
    def test_threshold_and_empty(self):
        self.assertEqual(decode([(0,.949)]),[])
        self.assertEqual(decode([]),[])
    def test_matching_unique(self):
        self.assertEqual(matching([1.,2.],[.5,1.5,2.5]),[(1.,.5),(2.,1.5)])
    def test_tolerance(self):
        self.assertEqual(matching([1.],[1.51]),[])
        self.assertEqual(matching([1.],[1.5]),[(1.,1.5)])
    def test_count_can_hide_errors(self):
        out=metrics([dict(truth=[1,5],pred=[1,9],pairs=[(1,1)],extras={9},misses={5})])
        self.assertEqual(out["count_MAE"],0)
        self.assertEqual(out["F1"],.5)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"manifest.json"
            path.write_text(json.dumps([{"id":"../bad","split":"train","events":[1],"coverage":[[0,2]]}]))
            with self.assertRaises(ValueError):
                read_manifest(path)
    def test_synthetic_manifest_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"demo"
            generate(root)
            records=read_manifest(root/"manifest.json")
            self.assertEqual([r["split"] for r in records],["train","train","val"])
            times=np.load(root/"aligned"/records[0]["id"]/"time.npy")
            starts,centers=eligible(times,records[0])
            self.assertEqual(int(labels(centers,records[0]["events"]).sum()),3)
            self.assertGreater(len(starts),3)

if __name__=="__main__":
    unittest.main()
