import re
import textworld.gym as tw_gym
import json
from itertools import islice
from pathlib import Path
from textworld import EnvInfos
from textworld.generator.dependency_tree import DependencyTree
from textworld.generator.game import ActionDependencyTree, EventProgression

MAX_POLICY_LENGTH = 200
_flatten = ActionDependencyTree.flatten
ActionDependencyTree.flatten = lambda self: islice(_flatten(self), MAX_POLICY_LENGTH)


MAX_TREE_OPERATIONS = 100_000


class PolicyTooComplex(Exception):
    """A dependency tree of TextWorld exceeded MAX_TREE_OPERATIONS."""


_tree_operations = 0
_node_push = DependencyTree._Node.push
_tree_push = DependencyTree.push


def _bounded_node_push(self, node):
    global _tree_operations
    _tree_operations += 1
    if _tree_operations > MAX_TREE_OPERATIONS:
        raise PolicyTooComplex()
    return _node_push(self, node)


def _bounded_tree_push(self, value, allow_multi_root=False):
    global _tree_operations
    _tree_operations = 0
    return _tree_push(self, value, allow_multi_root)


DependencyTree._Node.push = _bounded_node_push
DependencyTree.push = _bounded_tree_push

_compress_policy = EventProgression.compress_policy


def _safe_compress_policy(self, state):
    """Without compression when a candidate tree is too big: the policy stays valid, only maybe not the shortest."""
    tree, policy = self._tree, self._policy
    try:
        return _compress_policy(self, state)
    except PolicyTooComplex:
        self._tree, self._policy = tree, policy
        return False


EventProgression.compress_policy = _safe_compress_policy

SYSTEM_PROMPT = "You are playing a text-based adventure game. At each turn, you receive \
the game's response and must reply with exactly one command to progress \
toward the objective. Reply with the command only, in lowercase, without \
any explanation (e.g. \"go north\", \"open chest\", \"take key from chest\")."


REQUEST_INFOS = EnvInfos(
    admissible_commands=True,
    description=True,
    facts=True,
    feedback=True,
    intermediate_reward=False,
    inventory=True,
    last_action=True,
    last_command=True,
    lost=True,
    moves=True,
    objective=True,
    policy_commands=True,
    possible_commands=True,
    score=True,
    won=True
)

def clean_action(text):
    text = text.strip()
    return text.split("\n")[0].strip().lower() if text else ""


def truncate_history(history, max_turns):
    """Keep the system message, the first user message and the last `max_turns` turns (None: all)."""
    if max_turns is None:
        return history
    head, turns = history[:2], history[2:]
    return head + (turns[-2 * max_turns:] if max_turns > 0 else [])


def clean_feedback(text):
    """Remove the trailing status bar ("> ... -= Room =-score/moves")."""
    return re.sub(r">\s*-= .+ =-\d+/\d+\s*$", "", text).strip()


def initial_history(objective, description, inventory):
    """System prompt + first user message. Shared by the game loop and the dataset formatting."""
    return [
        { "role": "system", "content": SYSTEM_PROMPT },
        { "role": "user", "content": f"Objective: {objective}\nDescription: {description}\nInventory: {inventory}" },
    ]


class GameSession:
    """One game being played: its environment, the history shown to the policy and the raw trajectory."""

    def __init__(self, game_file, max_steps=50):
        self.max_steps = max_steps
        self.env = tw_gym.make(tw_gym.register_game(str(game_file), REQUEST_INFOS, max_episode_steps=max_steps))
        ob, self.infos = self.env.reset()

        self.history = initial_history(self.infos["objective"], self.infos["description"], self.infos["inventory"])
        self.trajectory = { "game_id": Path(game_file).stem, "objective": self.infos["objective"], "steps": [] }
        self.done = False

    def step(self, action):
        """Play `action`: record the step, then update the history with the game's answer."""
        step = {
            "description": self.infos["description"],
            "inventory": self.infos["inventory"],
            "feedback": self.infos["feedback"],
            "admissible_commands": self.infos["admissible_commands"],
            "policy_commands": self.infos["policy_commands"],
            "action": action,
        }

        try:
            ob, score, done, self.infos = self.env.step(action)
        except PolicyTooComplex:
            step["score"] = self.infos.get("score", 0)
            self.trajectory["steps"].append(step)
            self.trajectory["aborted"] = True
            self.done = True
            return
        step["score"] = score
        self.trajectory["steps"].append(step)

        self.history.append({ "role": "assistant", "content": action })
        self.history.append({ "role": "user", "content": f"Feedback: {clean_feedback(self.infos['feedback'])}" })

        self.done = done or len(self.trajectory["steps"]) >= self.max_steps

    def close(self):
        """Close the environment and return the trajectory of the game."""
        self.env.close()
        self.trajectory["final_feedback"] = self.infos["feedback"]
        self.trajectory["won"] = self.infos["won"]
        self.trajectory["lost"] = self.infos["lost"]
        self.trajectory["moves"] = len(self.trajectory["steps"])
        self.trajectory["final_policy_length"] = len(self.infos["policy_commands"])
        return self.trajectory


def choose_actions(policy, sessions):
    """Next action of every session. A policy with an `act_batch` method gets all the histories at once."""
    histories = [session.history for session in sessions]
    infos = [session.infos for session in sessions]
    if hasattr(policy, "act_batch"):
        return policy.act_batch(histories, infos)
    return [policy(history, info) for history, info in zip(histories, infos)]


def play_games(game_files, policy, max_steps=50, batch_size=1):
    """Play the games `batch_size` at a time and yield (index, trajectory) as each one finishes."""
    queue = iter(enumerate(game_files))
    active = {}
    try:
        while True:
            while len(active) < batch_size and (item := next(queue, None)) is not None:
                index, game_file = item
                active[index] = GameSession(game_file, max_steps)
            if not active:
                break

            sessions = list(active.items())
            actions = choose_actions(policy, [session for _, session in sessions])
            for (index, session), action in zip(sessions, actions):
                session.step(action)
                if session.done:
                    del active[index]
                    yield index, session.close()
    finally:
        for session in active.values():
            session.env.close()


def play(game_file, policy, max_steps=50):
    """Play the game stored in `game_file` with `policy` and return its trajectory."""
    for _, trajectory in play_games([game_file], policy, max_steps):
        return trajectory

if __name__ == "__main__":
    from policies import ExpertPolicy

    trajectory = play("data/simple/train/simple-0.z8", ExpertPolicy())
    print(json.dumps(trajectory, ensure_ascii=False, indent=2))