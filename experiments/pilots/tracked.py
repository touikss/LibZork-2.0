"""Pilot only: appends a state summary built from the game text alone (never admissible/policy commands)."""
import os, re, runpy, sys
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "project")
sys.path.insert(0, SRC)
import core, process_games
OPP={"north":"south","south":"north","east":"west","west":"east"}
def room_of(d):
    m=re.search(r"-= (.+?) =-", d or ""); return m.group(1) if m else "?"
class Tracker:
    def __init__(self): self.room=None; self.visited=[]; self.edges={}; self.things={}
    def update(self, description, inventory, action=None):
        room=room_of(description)
        if action and action.startswith("go ") and self.room and room!=self.room and action[3:] in OPP:
            d=action[3:]; self.edges.setdefault(self.room,{})[d]=room; self.edges.setdefault(room,{})[OPP[d]]=self.room
        self.room=room
        if room not in self.visited: self.visited.append(room)
        body=description.split("=-",1)[-1]
        self.things[room]=sorted(set(m.strip() for m in re.findall(r"\b(locked [\w' -]+?|closed [\w' -]+?)(?=[.,!]| leading| that| to the| and\b)", body)))
        dirs=[d for d in ("north","east","south","west") if re.search(rf"\b{d}\b", body)]
        exits=", ".join(f"{d} (to {self.edges[room][d]})" if d in self.edges.get(room,{}) else f"{d} (unexplored)" for d in dirs)
        seen="; ".join(f"{r}: {', '.join(self.things[r])}" for r in self.visited if self.things.get(r))
        return f"State:\nLocation: {room}\nVisited: {', '.join(self.visited)}\nExits: {exits or 'none'}\nLocked or closed: {seen or 'none'}\n{inventory.strip()}"
_init, _step = core.GameSession.__init__, core.GameSession.step
def init(self, game_file, max_steps=50):
    _init(self, game_file, max_steps); self.tracker=Tracker()
    self.history[1]["content"] += "\n"+self.tracker.update(self.infos["description"], self.infos["inventory"])
def step(self, action):
    n=len(self.history); _step(self, action)
    if len(self.history)>n: self.history[-1]["content"] += "\n"+self.tracker.update(self.infos["description"], self.infos["inventory"], action)
core.GameSession.__init__, core.GameSession.step = init, step
_build = process_games.build_history
def build(trajectory):
    h=_build(trajectory); tr=Tracker(); steps=trajectory["steps"]
    for j,s in enumerate(steps):
        h[1+2*j]["content"] += "\n"+tr.update(s["description"], s["inventory"], steps[j-1]["action"] if j else None)
    return h
process_games.build_history = build
if __name__=="__main__":
    script=sys.argv[1]; sys.argv=[script]+sys.argv[2:]
    runpy.run_path(f"{SRC}/{script}.py", run_name="__main__")
