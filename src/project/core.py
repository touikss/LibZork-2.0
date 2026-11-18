import re
import textworld.gym as tw_gym
import json
from pathlib import Path
from textworld import EnvInfos

SYSTEM_PROMPT = "You are playing a text-based adventure game. At each turn, you receive \
the game's response and must reply with exactly one command to progress \
toward the objective. Reply with the command only, in lowercase, without \
any explanation (e.g. \"go north\", \"open chest\", \"take key from chest\")."


REQUEST_INFOS = EnvInfos(
    admissible_commands=True,
    description=True,
    facts=True,
    feedback=True,
    intermediate_reward=True,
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
    """System prompt + first user message. Shared by `loop` and the dataset formatting."""
    return [
        { "role": "system", "content": SYSTEM_PROMPT },
        { "role": "user", "content": f"Objective: {objective}\nDescription: {description}\nInventory: {inventory}" },
    ]


def loop(env, policy, max_steps=50):
    """Play one game and return the raw trajectory (one dict per step)."""
    ob, infos = env.reset()

    history = initial_history(infos["objective"], infos["description"], infos["inventory"])
    trajectory = { "objective": infos["objective"], "steps": [] }

    for _ in range(max_steps):

        action = policy(history, infos)

        step = {
            "description": infos["description"],
            "inventory": infos["inventory"],
            "feedback": infos["feedback"],
            "admissible_commands": infos["admissible_commands"],
            "policy_commands": infos["policy_commands"],
            "action": action,
        }

        ob, score, done, infos = env.step(action)
        step["score"] = score
        trajectory["steps"].append(step)

        history.append({ "role": "assistant", "content": action })
        history.append({ "role": "user", "content": f"Feedback: {clean_feedback(infos['feedback'])}" })

        if done:
            break

    trajectory["final_feedback"] = infos["feedback"]
    trajectory["won"] = infos["won"]
    trajectory["lost"] = infos["lost"]
    trajectory["moves"] = len(trajectory["steps"])
    return trajectory

def play(game_file, policy, max_steps=50):
    """Play the game stored in `game_file` with `policy` and return its trajectory."""
    env = tw_gym.make(tw_gym.register_game(str(game_file), REQUEST_INFOS, max_episode_steps=max_steps))
    trajectory = loop(env, policy, max_steps)
    env.close()
    return { "game_id": Path(game_file).stem, **trajectory }

if __name__ == "__main__":
    from policies import ExpertPolicy

    trajectory = play("data/simple/train/simple-0.z8", ExpertPolicy())
    print(json.dumps(trajectory, ensure_ascii=False, indent=2))