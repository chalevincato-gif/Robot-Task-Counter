"""Illustrate decoding and scoring with deliberately synthetic probabilities."""
import json
from src.events import decode
from src.scoring import matching, metrics

def main():
    truth = [4.,10.,17.]
    line = [[i/2, .1] for i in range(45)]
    for t,p in [(3.5,.96),(4.,.99),(4.5,.97),(10.,.98),(21.,.96)]:
        line[int(t*2)][1] = p
    pred = decode(line)
    pairs = matching(truth,pred)
    item = dict(truth=truth,pred=pred,pairs=pairs,extras=set(pred)-{b for a,b in pairs},misses=set(truth)-{a for a,b in pairs})
    print(json.dumps({"synthetic": True,"truth":truth,"predictions":pred,"matches":pairs,"metrics":metrics([item])},indent=2))

if __name__ == "__main__":
    main()
