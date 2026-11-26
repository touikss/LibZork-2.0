"""Observation-only scripted agent: no map knowledge. It knows the final command (what the brief objective states),
sees what is in the current room (admissible commands as a proxy for the room text), and explores by nearest frontier."""
import os, re, sys, json, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "project")
sys.path.insert(0, SRC)
from core import play
OPP = {"north":"south","south":"north","east":"west","west":"east"}
KEY = re.compile(r"\b(key|keycard|passkey|latchkey)$")
def room_of(d):
    m = re.search(r"-= (.+?) =-", d or ""); return m.group(1).lower() if m else "?"
def prefix(k): return KEY.sub("", k).strip()
class Explorer:
    def __init__(self): self.reset()
    def reset(self):
        self.goal=None; self.edges=collections.defaultdict(dict); self.prev=None; self.last=None; self.played=set(); self.seen=collections.defaultdict(set); self.exits=collections.defaultdict(set); self.used=set(); self.dead=set(); self.inv_seen=collections.defaultdict(set); self.objective=""
    def path(self, room, target):
        """first direction of the shortest known path to a room satisfying target(r, d)"""
        q=collections.deque([(room,None)]); done={room}
        while q:
            r,first=q.popleft()
            t=target(r)
            if t and first is not None: return first
            if t and first is None and t is not True: return t
            for d,n in self.edges[r].items():
                if n not in done: done.add(n); q.append((n, first or d))
        return None
    def __call__(self, history, infos):
        if len(history)==2:
            self.reset(); self.goal=infos["policy_commands"][-1].lower(); self.objective=infos["objective"].lower()
        adm=[c.lower() for c in infos["admissible_commands"]]; A=set(adm)
        room=room_of(infos["description"])
        if self.last and self.last.startswith("go ") and self.prev and room!=self.prev:
            d=self.last[3:]; self.edges[self.prev][d]=room; self.edges[room][OPP[d]]=self.prev
        self.exits[room]={c[3:] for c in adm if c.startswith("go ")}
        self.seen[room]|={c[8:] for c in adm if c.startswith("examine ")}
        inv=infos["inventory"].lower()
        def act(c):
            self.prev,self.last=room,c
            if not c.startswith("go "): self.played.add((room,c))
            return c
        g=self.goal
        gverb=g.split(" ",1)[0]
        gwords=re.split(r" (?:from|on|into|with) ", g.split(" ",1)[1]) if " " in g else []
        names=[m for m in re.findall(r"(?:in|inside|within|of) the ([\w' -]+?)(?:'s\b|[.,!]|$)", self.objective) if not any(m in o or o in m for o in gwords)]
        groom=names[-1] if names else None
        def frontier(r):
            f=[x for x in sorted(self.exits[r]) if x not in self.edges[r]]
            return f[0] if f else False
        in_room=groom is None or groom==room or groom in room
        if g in A and in_room: return act(g)
        if gverb=="lock" and len(gwords)==2 and gwords[1] in inv and f"close {gwords[0]}" in A: return act(f"close {gwords[0]}")
        def fresh(c): return (room,c) not in self.played
        for c in adm:
            if c.startswith("take ") and fresh(c):
                o=re.split(r" from ",c[5:])[0]
                if KEY.search(o) or o in gwords: return act(c)
        for c in adm:
            if c.startswith("unlock ") and fresh(c):
                self.used.add(c.split(" with ")[1]); return act(c)
        for c in adm:
            if c.startswith("open ") and fresh(c) and not (gverb in ("close","lock") and c[5:]==gwords[0] and in_room): return act(c)
        wanted=[o for o in gwords if o not in inv and o not in self.seen[room]]
        keys=[w for w in re.findall(r"(?:an?|the) ([\w' -]+?(?:key|keycard|passkey|latchkey))\b", inv) if w not in self.used]
        match=lambda k,o: not KEY.search(o) and (o.startswith(prefix(k)+" ") if prefix(k) else " " not in o)
        for k in keys:
            for o in self.seen[room]:
                if match(k,o): self.dead.add((k,o))
        self.inv_seen[room].add(inv)
        def useful(r):
            if r==room or inv in self.inv_seen[r]: return False
            for o in self.seen[r]:
                if o in wanted: return True
                if any(match(k,o) and (k,o) not in self.dead for k in keys): return True
            return False
        if g in A or (groom and not in_room and all(o in inv or o in self.seen[room] for o in gwords)):
            d=self.path(room,lambda r: r!=room and groom in r) if groom else None
            if d and f"go {d}" in A: return act(f"go {d}")
        d=self.path(room,useful)
        if d and f"go {d}" in A: return act(f"go {d}")
        d=self.path(room,frontier)
        if d and f"go {d}" in A: return act(f"go {d}")
        if g in A: return act(g)
        gos=[c for c in adm if c.startswith("go ")]
        if gos: return act(gos[len(self.played)%len(gos)] if False else gos[hash(len(history))%len(gos)])
        return act("look")
def run(f):
    t=play(f, Explorer(), 60)
    return {"game":Path(f).stem,"won":t["won"],"moves":t["moves"],"L0":len(t["steps"][0]["policy_commands"]),"actions":[s["action"] for s in t["steps"]]}
if __name__=="__main__":
    ds=sys.argv[1]; split=sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else None
    files=sorted(Path(f"data/{ds}/{split}").glob("*.z8"))[:n]
    with ProcessPoolExecutor(8) as p: R=list(p.map(run,files))
    json.dump(R,open(f"explorer_{ds}_{split}.json","w"))
    N=len(R)
    print(ds,split,N,"won@60 %.1f"%(100*sum(r["won"] for r in R)/N), {m:round(100*sum(r["won"] and r["moves"]<=m for r in R)/N,1) for m in (15,20,25,30,35,50)})
    W=[r for r in R if r["won"] and r["moves"]<=35]; print("mean moves when won<=35 %.1f; optimal L0 %.1f"%(sum(r["moves"] for r in W)/len(W), sum(r["L0"] for r in W)/len(W)))
