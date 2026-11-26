"""Live demo: a model plays a TextWorld game turn by turn, and you can type commands too.

Run from the root of the project (the games are read in data/): uv run streamlit run src/project/demo_app.py
The model sees exactly what it saw in training and evaluation (core.GameSession). The colors and the expert's
next command are only shown to the audience, never given to the model.
"""
from pathlib import Path

import streamlit as st

from core import SYSTEM_PROMPT, GameSession, clean_action, clean_feedback

DATA_FOLDER = Path("data")
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODELS = {
    "BC (bc-all-6ep)": "models/LibZork2.0",
    "Targeted DAgger (bc-all-6ep+dagger-progress-2it, iteration 2)": "checkpoints/bc-all-6ep+dagger-progress-2it/iteration-0002",
    "DAgger (bc-all-6ep+dagger-20it)": "checkpoints/night/checkpoints/bc-all-6ep+dagger-20it/final",
    "Base model (no adapter)": None,
}
DEFAULT_DATASET = "large-linear-brief"
DEFAULT_GAME = "large-linear-brief-910036"


def max_steps(dataset):
    """Same limits as the evaluations (eval_all.sh)."""
    if dataset == "small-linear-detailed-novel":
        return 20
    return 25 if dataset.startswith("small-") else 35


@st.cache_data
def datasets():
    return sorted(folder.name for folder in DATA_FOLDER.iterdir() if any((folder / "test").glob("*.z8")))


@st.cache_data
def games(dataset):
    return [path.stem for path in sorted((DATA_FOLDER / dataset / "test").glob("*.z8"))]


@st.cache_resource(max_entries=1, show_spinner="Loading the model...")
def load_policy(adapter):
    """One model at a time on the GPU: choosing another one replaces it."""
    from evaluate import adapter_base_model
    from policies import load_llm_policy

    return load_llm_policy(adapter_base_model(adapter) if adapter else DEFAULT_MODEL, adapter)


def available_models():
    return {label: path for label, path in MODELS.items()
            if path is None or (Path(path) / "adapter_model.safetensors").exists()}


def new_game(dataset, game, steps):
    if "game" in st.session_state:
        st.session_state.game.env.close()
    st.session_state.game = GameSession(DATA_FOLDER / dataset / "test" / f"{game}.z8", steps)
    st.session_state.turns = []
    st.session_state.game_key = (dataset, game, steps)


def play(action, player):
    """Play `action` and record what the audience is shown about it."""
    game = st.session_state.game
    if game.done:
        return
    admissible = {command.lower() for command in game.infos["admissible_commands"]}
    plan = game.infos["policy_commands"]
    game.step(action)
    after = game.infos["policy_commands"]
    aborted = game.trajectory.get("aborted", False)
    st.session_state.turns.append({
        "player": player,
        "action": action,
        "invalid": action.lower() not in admissible,
        "progress": game.infos["won"] or bool(plan and after and len(after) < len(plan)),
        "expert": plan[0] if plan else None,
        "score": game.trajectory["steps"][-1]["score"],
        "feedback": "(the game was aborted)" if aborted else clean_feedback(game.infos["feedback"]),
    })


def model_turn():
    policy = load_policy(MODELS[st.session_state.model])
    policy.temperature = st.session_state.temperature
    play(policy.act_batch([st.session_state.game.history])[0], "model")


def human_turn():
    action = clean_action(st.session_state.command or "")
    if action:
        play(action, "you")


def show_turn(turn, number):
    avatar = ":material/smart_toy:" if turn["player"] == "model" else ":material/person:"
    with st.chat_message("assistant", avatar=avatar):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{number}.** `{turn['action']}`")
            if turn["invalid"]:
                st.badge("Invalid", icon=":material/block:", color="red")
            elif turn["progress"]:
                st.badge("Progress", icon=":material/trending_up:", color="green")
            if turn["player"] == "you":
                st.badge("Typed by you", color="gray")
        if st.session_state.show_expert and turn["expert"] and turn["expert"] != turn["action"]:
            st.caption(f"The expert would have played `{turn['expert']}`")
    with st.chat_message("user", avatar=":material/sports_esports:"):
        st.text(f"Feedback: {turn['feedback']}")


def status(game):
    if game.infos["won"]:
        return "Won"
    if game.infos["lost"]:
        return "Lost"
    return "Out of moves" if game.done else "Playing"


st.set_page_config(page_title="TextWorld live", page_icon=":material/sports_esports:", layout="wide")

all_datasets = datasets()
if not all_datasets:
    st.error(f"No game found in {DATA_FOLDER.resolve()}/<dataset>/test/: run the app from the root of the project.",
             title="No games")
    st.stop()
models = available_models()

with st.sidebar:
    st.header("Settings")
    st.selectbox("Model", list(models), key="model")
    dataset = st.selectbox("Dataset", all_datasets,
                           index=all_datasets.index(DEFAULT_DATASET) if DEFAULT_DATASET in all_datasets else 0)
    game_ids = games(dataset)
    game_id = st.selectbox("Game", game_ids, index=game_ids.index(DEFAULT_GAME) if DEFAULT_GAME in game_ids else 0)
    steps = st.number_input("Maximum moves", min_value=1, max_value=100, value=max_steps(dataset))
    st.slider("Temperature", 0.0, 1.5, 0.0, 0.1, key="temperature",
              help="0: greedy, as in the evaluations. Above 0, the commands are sampled.")
    st.toggle("Show the expert's next command", key="show_expert",
              help="Shown to the audience only: the model never sees it.")
    restart = st.button("Restart the game", icon=":material/restart_alt:", width="stretch")

if restart or st.session_state.get("game_key") != (dataset, game_id, steps):
    new_game(dataset, game_id, steps)
game = st.session_state.game
turns = st.session_state.turns

st.title("TextWorld live")
with st.container(horizontal=True):
    st.metric("Moves", f"{len(turns)} / {steps}", border=True)
    st.metric("Invalid commands", sum(turn["invalid"] for turn in turns), border=True)
    st.metric("Status", status(game), border=True)

with st.expander("System prompt (the model's instructions)"):
    st.text(SYSTEM_PROMPT)
with st.chat_message("user", avatar=":material/sports_esports:"):
    st.text(game.history[1]["content"])
for number, turn in enumerate(turns, 1):
    show_turn(turn, number)

if not game.done:
    with st.container(horizontal=True):
        st.button("Next move", icon=":material/play_arrow:", type="primary", on_click=model_turn)
        play_all = st.button("Play to the end", icon=":material/fast_forward:")
    if play_all:
        with st.spinner("The model is playing..."):
            while not game.done:
                model_turn()
                show_turn(st.session_state.turns[-1], len(st.session_state.turns))
        st.rerun()
    st.chat_input("Type a command to play it yourself", key="command", on_submit=human_turn)
else:
    st.info(f"{status(game)} in {len(turns)} moves.", icon=":material/flag:", title="Game over")
