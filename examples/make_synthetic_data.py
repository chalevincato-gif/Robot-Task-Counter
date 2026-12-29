"""Generate toy aligned arrays; never use these for real performance claims."""
import argparse
import json
from pathlib import Path
import numpy as np

def generate(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    manifest = []
    for i, split in enumerate(("train","train","val")):
        rid = f"synthetic_{i+1:02d}"
        folder = output / "aligned" / rid
        folder.mkdir(parents=True)
        time = np.arange(220,dtype=np.float64)/10
        events = [4.45+i*.5,11.45+i*.5,17.45+i*.5]
        activity = sum(np.exp(-((time-t)/.35)**2) for t in events)
        pose = rng.normal(0,.01,(len(time),6)).astype(np.float32)
        pose[:,0] += .2*activity
        pose[:,1] += .1*np.sin(time)
        rgb = rng.normal(0,.05,(len(time),512)).astype(np.float32)
        rgb[:,:16] += activity[:,None].astype(np.float32)
        for name,data in (("time",time),("pose",pose),("rgb",rgb)):
            np.save(folder/(name+".npy"),data,allow_pickle=False)
        manifest.append({"id":rid,"split":split,"events":events,"coverage":[[0.,21.9]],"uncertain":[]})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    generate(args.output)
