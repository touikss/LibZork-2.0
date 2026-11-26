import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from explorer import Explorer, play
ROOT=Path("data/large-brief")
OUT=Path("data/explorer-brief"); OUT.mkdir(parents=True, exist_ok=True)
def one(f): return play(str(f), Explorer(), 35)
if __name__=="__main__":
    for split in ("train","val"):
        files=sorted((ROOT/split).glob("*.z8"))
        with ProcessPoolExecutor(8) as p: T=list(p.map(one, files, chunksize=4))
        won=[t for t in T if t["won"]]
        with open(OUT/f"{split}.jsonl","x") as f:
            for t in won: f.write(json.dumps(t, ensure_ascii=False)+"\n")
        print(split,len(T),"won",len(won),"mean moves %.1f"%(sum(t["moves"] for t in won)/len(won)),flush=True)
