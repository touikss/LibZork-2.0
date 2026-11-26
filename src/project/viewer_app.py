"""Replay the exported games side by side (expert, baselines, models): streamlit run src/project/viewer_app.py"""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

VIEWER_FOLDER = Path("viewer")
SUFFIX = ".json.gz"
REFERENCE = "base"
POLICY_COLORS = { "expert": "#52525B", "random": "#A1A1AA", "base": "#F97316", "bc-all-6ep": "#2563EB",
                  "bc-all-6ep+dagger-progress-2it": "#8B5CF6" }
OTHER_COLORS = ["#22C55E", "#EF4444", "#EAB308", "#0EA5E9"]


@st.cache_data
def _load(path, modified):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def load(name):
    """The exported games of `name` (<dataset>_<split>), read again when the file is regenerated."""
    path = VIEWER_FOLDER / f"{name}{SUFFIX}"
    return _load(str(path), path.stat().st_mtime)


def exports():
    return sorted(path.name.removesuffix(SUFFIX) for path in VIEWER_FOLDER.glob(f"*{SUFFIX}"))


def export_label(name):
    dataset, split = name.rsplit("_", 1)
    return f"{dataset} / {split}"


def policy_colors(names):
    others = iter(OTHER_COLORS * len(names))
    return [POLICY_COLORS.get(name) or next(others) for name in names]


TAGS = { "max_steps": "move limit reached", "lost": "game lost", "aborted": "aborted", "loop": "stuck in a loop",
         "invalid": "mostly invalid commands" }
KINDS = { "plan": ("On the expert's plan", "green"), "valid": ("Valid, off the plan", "gray"),
          "invalid": ("Invalid command", "red") }
CELL_STYLES = { "plan": "background-color: rgba(33, 195, 84, 0.2)",
                "invalid": "background-color: rgba(255, 43, 43, 0.18)" }


def markdown_text(text):
    """Game text shown literally in Markdown, with its line breaks."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:])", r"\\\1", text).replace("\n", "  \n")


def progressed(run):
    """For each turn, whether it brought the policy closer to winning than ever before (None when unknown)."""
    distance = run.get("distance")
    if not distance:
        return [None] * len(run["turns"])
    flags, best = [], distance[0]
    for after in distance[1:len(run["turns"]) + 1]:
        if after is None or best is None:
            flags.append(None)
        else:
            flags.append(after < best)
            best = min(best, after)
    return flags


def plural(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


def matches(game, won_by, not_won_by, tag):
    runs = game["runs"]
    if won_by and not (won_by in runs and runs[won_by]["won"]):
        return False
    if not_won_by and not (not_won_by in runs and not runs[not_won_by]["won"]):
        return False
    if tag:
        names = [not_won_by] if not_won_by else list(runs)
        return any(name in runs and tag in runs[name]["tags"] for name in names)
    return True


def metric_cards(policies):
    """Completion rate of each policy, in points above the base model when it was evaluated."""
    reference = next((p["metrics"] for p in policies if p["name"] == REFERENCE and p["metrics"]), None)
    with st.grid(len(policies)):
        for policy in policies:
            m = policy["metrics"]
            delta = None
            if m and reference:
                delta = round((m["completion_rate"] - reference["completion_rate"]) * 100, 1)
            details = None
            if m:
                details = (f"Mean moves: {m['mean_moves']:.1f}  \n"
                           f"Invalid commands: {m['invalid_action_rate'] * 100:.1f}%")
            st.metric(policy["label"], f"{m['completion_rate'] * 100:.1f}%" if m else None, delta, help=details,
                      border=True, height="stretch",
                      delta_description="pts vs base model" if delta is not None else None)


def metrics_table(policies):
    rows = []
    for policy in policies:
        m = policy["metrics"] or {}
        percent = lambda key: m[key] * 100 if m.get(key) is not None else None
        rows.append({
            "Policy": policy["label"] + ("" if policy["source"] else " (not evaluated)"),
            "Completion": percent("completion_rate"),
            "Mean moves": m.get("mean_moves"),
            "Mean moves (won games)": m.get("mean_moves_when_won"),
            "Invalid commands": percent("invalid_action_rate"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Metrics of each policy on these games", column_config={
        "Completion": st.column_config.NumberColumn(format="%.1f%%"),
        "Mean moves": st.column_config.NumberColumn(format="%.1f"),
        "Mean moves (won games)": st.column_config.NumberColumn(format="%.1f"),
        "Invalid commands": st.column_config.NumberColumn(format="%.1f%%"),
    })


def run_card(label, run):
    """Result of one policy on the game, with a few counts on its commands."""
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{label}**")
        if run is None:
            st.caption("Game not in this run.")
            return
        moves = plural(run["moves"], "move")
        if run["won"]:
            st.markdown(f":green[Won in {moves}]")
        else:
            st.markdown(f":orange[{'Lost' if run['lost'] else 'Not won'} after {moves}]")

        kinds = Counter(turn["kind"] for turn in run["turns"])
        seen, repeated = set(), 0
        for turn, progress in zip(run["turns"], progressed(run)):
            repeated += turn["action"] in seen and not progress
            seen.add(turn["action"])
        counts = [plural(kinds["invalid"], "invalid command"), f"{repeated} repeated without progress"]
        counts += [TAGS[tag] for tag in run["tags"] if tag in ("loop", "aborted")]
        st.caption(", ".join(counts))


def turns_frames(game, names, labels, limit):
    """Two frames indexed by turn, one column per policy: the commands as displayed, and their kinds."""
    texts, kinds = {}, {}
    for name in names:
        run = game["runs"].get(name)
        turns = (run["turns"] if run else [])[:limit]
        progress = progressed(run) if run else []
        seen = Counter()
        column = []
        for turn, closer in zip(turns, progress):
            seen[turn["action"]] += 1
            text = turn["action"] or "(empty)"
            if seen[turn["action"]] > 1 and not closer:
                text += f"  ×{seen[turn['action']]}"
            if turn["point"]:
                text += "  +1"
            column.append(text)
        texts[labels[name]] = column
        kinds[labels[name]] = [turn["kind"] for turn in turns]

    length = max((len(column) for column in texts.values()), default=0)
    index = pd.RangeIndex(1, length + 1, name="Turn")
    pad = lambda column: column + [None] * (length - len(column))
    return (pd.DataFrame({ k: pad(v) for k, v in texts.items() }, index=index),
            pd.DataFrame({ k: pad(v) for k, v in kinds.items() }, index=index))


def progress_chart(game, names, labels, limit):
    """Commands left in the expert's plan after each turn, one line per policy."""
    columns = {}
    for name in names:
        run = game["runs"].get(name)
        if run and "distance" in run:
            columns[name] = run["distance"] if limit is None else run["distance"][:limit + 1]
    if not columns:
        st.caption("Export the games again with `viewer.py` to see this chart.")
        return
    length = max(len(values) for values in columns.values())
    frame = pd.DataFrame({ labels[n]: v + [None] * (length - len(v)) for n, v in columns.items() },
                         index=pd.RangeIndex(0, length, name="Turn"), dtype=float)
    st.line_chart(frame, x_label="Turn", y_label="Commands left", color=policy_colors(list(columns)), height=260,
                  alt=f"Commands left in the expert's plan at each turn of {game['id']}")


def show_turn(label, run, row):
    if run is None or row >= len(run["turns"]):
        st.caption("No command at this turn.")
        return
    turn = run["turns"][row]
    st.subheader(f"Turn {row + 1}, {label}")
    with st.container(horizontal=True):
        kind, color = KINDS[turn["kind"]]
        st.badge(kind, color=color)
        if turn["point"]:
            st.badge("Point scored", color="green")
    st.markdown(f"**Command:** `{turn['action'].replace('`', '')}`")
    if turn["expert"]:
        st.markdown(f"**The expert would play:** `{turn['expert'].replace('`', '')}`")
    st.caption("Game response")
    st.code(turn["response"] or "(no response: the game was aborted)", language=None, wrap_lines=True)


def go_to_game(ids, delta):
    st.session_state.game = ids[(ids.index(st.session_state.game) + delta) % len(ids)]
    st.session_state.step = 0


def move_step(delta, longest):
    st.session_state.step = min(max(st.session_state.get("step", 0) + delta, 0), longest)


def reset_step():
    st.session_state.step = 0


st.set_page_config(page_title="TextWorld games", layout="wide")

if not exports():
    st.error("Run `python src/project/viewer.py` first.", title=f"No exported games in {VIEWER_FOLDER}/")
    st.stop()

with st.sidebar:
    name = st.selectbox("Games", exports(), format_func=export_label, key="data", bind="query-params",
                        on_change=reset_step)
    data = load(name)
    policies = data["policies"]
    labels = { p["name"]: p["label"] for p in policies }
    evaluated = [p["name"] for p in policies if p["source"]]

    shown = st.pills("Policies", evaluated, selection_mode="multi", default=evaluated, format_func=labels.get,
                     key=f"shown-{name}")

    st.subheader("Filter")
    choices = [None] + evaluated
    policy_name = lambda n: "Any" if n is None else labels[n]
    won_by = st.selectbox("Won by", choices, format_func=policy_name, key=f"won-{name}")
    not_won_by = st.selectbox("Not won by", choices, format_func=policy_name, key=f"not-won-{name}")
    tag = st.selectbox("Failure", [None] + list(TAGS), format_func=lambda t: "Any" if t is None else TAGS[t],
                       key=f"tag-{name}", help="For the *Not won by* policy if one is chosen, otherwise for any policy.")

    st.subheader("Display")
    step_mode = st.toggle("Step by step", on_change=reset_step,
                          help="Reveal the turns one at a time (Space: next turn, Backspace: previous turn).")

st.title(export_label(name))
max_steps = sorted({ p["max_steps"] for p in policies if p["max_steps"] })
st.caption(f"Each policy plays the same {len(data['games'])} games, never seen during training"
           + (f", with at most {' / '.join(map(str, max_steps))} moves per game" if max_steps else "")
           + ". The models only see the objective, the game's responses and the inventory.")
metric_cards(policies)
with st.expander("Detailed metrics"):
    metrics_table(policies)

games = [g for g in data["games"] if matches(g, won_by, not_won_by, tag)]
if not games:
    st.info("Change the filters in the sidebar.", title="No game matches the filters")
    st.stop()
by_id = { g["id"]: g for g in games }
ids = list(by_id)
current = st.session_state.get("game") or st.query_params.get("game")
if current not in by_id:
    current = ids[0]
st.session_state.game = current


def game_label(game_id):
    runs = by_id[game_id]["runs"]
    marks = "".join(("✓" if runs[n]["won"] else "✗") if n in runs else "·" for n in evaluated)
    return f"{game_id}   {marks}"


st.space("small")
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.button("Previous", icon=":material/chevron_left:", on_click=go_to_game, args=(ids, -1), shortcut="Left")
    st.selectbox("Game", ids, format_func=game_label, key="game", bind="query-params", on_change=reset_step,
                 width=480, help="✓ won, ✗ not won, in this order: " + ", ".join(labels[n] for n in evaluated))
    st.button("Next", icon=":material/chevron_right:", icon_position="right", on_click=go_to_game, args=(ids, 1),
              shortcut="Right")
    st.caption(f"Game {ids.index(current) + 1} of {len(ids)}"
               + (f" (filtered from {len(data['games'])})" if len(ids) < len(data["games"]) else ""))
game = by_id[st.session_state.game]

with st.container(border=True):
    if "objective" in game:
        st.markdown(f"**Objective.** {markdown_text(game['objective'])}")
        st.markdown(f"**Inventory.** {markdown_text(game['inventory'])}")
        with st.expander("Starting room"):
            st.markdown(markdown_text(game["description"]))
    else:
        st.markdown(markdown_text(game["intro"]))

shown = [n for n in evaluated if n in (shown or [])]
if not shown:
    st.info("Select at least one policy in the sidebar.", title="No policy selected")
    st.stop()

with st.grid(len(shown)):
    for policy in shown:
        run_card(labels[policy], game["runs"].get(policy))

limit = None
if step_mode:
    longest = max(len(game["runs"][n]["turns"]) if n in game["runs"] else 0 for n in shown)
    st.session_state.step = min(st.session_state.get("step", 0), longest)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Previous turn", on_click=move_step, args=(-1, longest), shortcut="Backspace")
        st.button("Next turn", on_click=move_step, args=(1, longest), shortcut="Space", type="primary")
        st.progress(st.session_state.step / longest if longest else 1.0,
                    text=f"Turn {st.session_state.step} of {longest}")
    limit = st.session_state.step

texts, kinds = turns_frames(game, shown, labels, limit)
styled = texts.style.apply(lambda _: kinds.map(lambda kind: CELL_STYLES.get(kind, "")), axis=None)

grid, detail = st.columns([3, 2])
with grid:
    st.caption("Cells in :green-background[green] follow the expert's remaining plan, cells in "
               ":red-background[red] are invalid commands, the others are valid but off the plan. "
               "×3 marks the third time a command is played without getting closer to the goal, +1 a point scored.")
    event = st.dataframe(styled, key=f"turns-{name}-{game['id']}", on_select="rerun", selection_mode="single-cell",
                         height="content", placeholder="", alt=f"Commands played by each policy in {game['id']}",
                         column_config={ "_index": st.column_config.NumberColumn("Turn", width="small",
                                                                                 pinned=True) })
with detail:
    with st.container(border=True):
        st.subheader("Progress")
        st.caption("Commands left in the expert's plan after each turn. The game is won at 0.")
        progress_chart(game, shown, labels, limit)
    with st.container(border=True):
        cells = event.selection.cells
        if cells:
            row, column = cells[0]
            policy = next(n for n in shown if labels[n] == column)
            show_turn(column, game["runs"].get(policy), row)
        else:
            st.caption("Click a command in the table to read the game's response.")
