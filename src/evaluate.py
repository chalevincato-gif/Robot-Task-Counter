"""Evaluate checkpoints against a private recording-level manifest."""
import argparse
import json
from pathlib import Path
from .dataset import read_manifest
from .events import decode
from .scoring import matching, metrics

def evaluate(manifest, cache, weights, split):
    from .inference import predict
    groups = {k: [] for k in "ABC"}
    for record in read_manifest(manifest):
        if record["split"] != split:
            continue
        predictions = predict(cache/record["id"],weights)
        inside = lambda t: any(a<=t<=b for a,b in record["coverage"]) and not any(a<=t<=b for a,b in record.get("uncertain",[]))
        truth = [t for t in record["events"] if inside(t)]
        for k, result in predictions.items():
            line = [(t,p) for t,p in result["line"] if inside(t)]
            pred = decode(line)
            pairs = matching(truth,pred)
            groups[k].append(dict(truth=truth,pred=pred,pairs=pairs,extras=set(pred)-{b for a,b in pairs},misses=set(truth)-{a for a,b in pairs}))
    if not groups["A"]:
        raise ValueError("No recordings in selected split")
    return {k:metrics(items) for k,items in groups.items()}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--split",choices=["val","test"],default="val")
    args = p.parse_args()
    print(json.dumps(evaluate(args.manifest,args.cache,args.weights,args.split),indent=2))

if __name__ == "__main__":
    main()
