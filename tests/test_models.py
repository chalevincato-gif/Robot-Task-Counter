import importlib.util
import tempfile
import unittest
from pathlib import Path

@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch dependency unavailable")
class TestNeuralPipeline(unittest.TestCase):
    def test_shapes(self):
        import torch
        from src.models import Net, Detector
        from src.inference import motion
        from src import models
        pose=torch.zeros(30,6)
        indices=torch.tensor([0,5])[:,None]+torch.arange(20)
        state=motion(models,pose,indices)
        self.assertEqual(tuple(state.shape),(2,20,26))
        vision=torch.rand(2,20,512)
        for net,x in [(Net(0,"vision"),vision),(Detector("motion","GRU"),state),(Net(26,"gate"),torch.cat([state,vision],2))]:
            self.assertEqual(tuple(net(x).shape),(2,))
    def test_synthetic_end_to_end(self):
        import torch
        from examples.make_synthetic_data import generate
        from src.dataset import read_manifest
        from src.train import split_data,fit
        from src.inference import predict
        from src.evaluate import evaluate
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"demo"
            generate(root)
            weights=root/"weights"
            weights.mkdir()
            m,v,y=split_data(root/"aligned",read_manifest(root/"manifest.json"))
            for k,x in [("A",v),("B",m),("C",torch.cat([m,v],2))]:
                fit(k,x,y,42,1,weights)
            result=predict(root/"aligned"/"synthetic_03",weights)
            self.assertEqual(set(result),set("ABC"))
            self.assertTrue(all(v["line"] for v in result.values()))
            metrics=evaluate(root/"manifest.json",root/"aligned",weights,"val")
            self.assertTrue(all(m["recordings"]==1 for m in metrics.values()))
