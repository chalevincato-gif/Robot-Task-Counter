"""CLI for inference on a single aligned recording."""
import argparse
import json
from pathlib import Path
from .inference import predict

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    results = predict(args.recording, args.weights)
    for result in results.values():
        result["count"] = len(result["pred"])
    payload = json.dumps(results, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(payload + "\n")
    else:
        print(payload)

if __name__ == "__main__":
    main()
