import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import textworld.generator as tw_generator
from textworld import GameOptions
from textworld.challenges.tw_simple.simple import make as make_simple_game
from textworld.generator import compile_game, make_game

DATA_FOLDER = Path("data")
SPLITS = ["train", "val", "test"]
VOCABULARIES = {"house": None, "novel": Path(__file__).parent / "novel_vocabulary.twg"}
MAX_FIRST_SEED = 1_000_000


def make_options(seed, path, overwrite=False):
    options = GameOptions()
    options.force_recompile = overwrite
    options.seeds = {"map": seed, "objects": seed, "quest": seed, "grammar": seed}
    options.path = str(path)
    return options


def generate_simple_game(seed, path, overwrite, test, goal, rewards):
    """tw-simple: fixed house and quest skeleton, only the text settings can be chosen."""
    options = make_options(seed, path, overwrite)
    settings = {"rewards": rewards, "goal": goal, "test": test}
    game = make_simple_game(settings, options)
    return compile_game(game, options)


def make_game_with_vocabulary(options, vocabulary_file=None):
    """make_game, with the rules of `vocabulary_file` replacing those of the house grammar."""
    if vocabulary_file is None:
        return make_game(options)

    original_make_grammar = tw_generator.make_grammar

    def make_grammar(*args, **kwargs):
        grammar = original_make_grammar(*args, **kwargs)
        grammar._parse(str(vocabulary_file))
        return grammar

    tw_generator.make_grammar = make_grammar
    try:
        return make_game(options)
    finally:
        tw_generator.make_grammar = original_make_grammar


def generate_custom_game(seed, path, overwrite, world_size, nb_objects, quest_min_length, quest_max_length,
                         quest_breadth, goal="detailed", vocabulary="house"):
    """tw-make custom: random map and quest, sized by the given parameters."""
    options = make_options(seed, path, overwrite)
    options.nb_rooms = world_size
    options.nb_objects = nb_objects
    options.chaining.min_length = quest_min_length
    options.chaining.max_length = quest_max_length
    options.chaining.max_depth = quest_max_length
    options.quest_breadth = quest_breadth
    options.grammar.only_last_action = goal == "brief"
    game = make_game_with_vocabulary(options, VOCABULARIES[vocabulary])
    game.metadata["desc"] = "Custom game"
    game.metadata["seeds"] = options.seeds
    game.metadata["world_size"] = world_size
    game.metadata["nb_objects"] = nb_objects
    game.metadata["quest_length"] = [quest_min_length, quest_max_length]
    game.metadata["quest_breadth"] = quest_breadth
    game.metadata["goal"] = goal
    game.metadata["vocabulary"] = vocabulary
    return compile_game(game, options)


def generate_split(split, seeds, args):
    """Generate one game per seed in data/<name>/<split>/, named <name>-<seed>."""
    folder = DATA_FOLDER / args.name / split
    paths = {seed: folder / f"{args.name}-{seed}" for seed in seeds}

    expected = {path.name for path in paths.values()}
    unexpected = [f.name for f in folder.glob("*.z8") if f.stem not in expected]
    if unexpected:
        raise SystemExit(
            f"{folder} already contains {len(unexpected)} games that are not part of this split "
            f"(e.g. {unexpected[0]}). Delete the folder or use another --name."
        )

    failed = []
    with ProcessPoolExecutor() as pool:
        futures = {}
        for seed, path in paths.items():
            if args.mode == "simple":
                future = pool.submit(generate_simple_game, seed, path, args.overwrite, split == "test", args.goal, args.rewards)
            else:
                future = pool.submit(generate_custom_game, seed, path, args.overwrite, args.world_size, args.nb_objects,
                                     args.quest_min_length, args.quest_max_length, args.quest_breadth, args.goal,
                                     args.vocabulary)
            futures[future] = seed

        for done, future in enumerate(as_completed(futures), 1):
            seed = futures[future]
            try:
                print(f"[{split}] {done}/{len(futures)} seed={seed} -> {future.result()}", flush=True)
            except Exception as error:
                failed.append(seed)
                print(f"[{split}] {done}/{len(futures)} seed={seed} FAILED: {error!r}", flush=True)

    if failed:
        print(f"[{split}] {len(failed)} games could not be generated, seeds: {sorted(failed)}", flush=True)
    return sorted(failed)


def describe(values):
    """min / mean / max and the count of each value."""
    return {
        "min": min(values),
        "mean": round(sum(values) / len(values), 2),
        "max": max(values),
        "counts": {str(value): count for value, count in sorted(Counter(values).items())},
    }


def read_game(json_file):
    """What the summary needs from the .json that TextWorld writes next to each game."""
    with open(json_file) as f:
        game = json.load(f)

    entity_types = [info["type"] for _, info in game["infos"]]

    def names(keep):
        return sorted({info["name"] for _, info in game["infos"] if keep(info["type"]) and info["name"]})

    solution = tuple(game["metadata"].get("walkthrough") or [])
    return {
        "seed": game["metadata"].get("seeds", {}).get("map"),
        "solution": solution,
        "skeleton": tuple(command.split()[0] for command in solution),
        "objective_words": len(game["objective"].split()),
        "rooms": entity_types.count("r"),
        "doors": entity_types.count("d"),
        "objects": sum(1 for t in entity_types if t not in {"r", "d", "P", "I"}),
        "room_names": names(lambda t: t == "r"),
        "door_names": names(lambda t: t == "d"),
        "object_names": names(lambda t: t not in {"r", "d", "P", "I"}),
    }


def count_names(games, key):
    """name -> number of games of the split that contain it, most frequent first."""
    return dict(Counter(name for game in games for name in game[key]).most_common())


def summarize_split(games, train_games):
    seeds = [game["seed"] for game in games if game["seed"] is not None]
    summary = {
        "games": len(games),
        "seeds": [min(seeds), max(seeds)] if seeds else None,
        "solution_length": describe([len(game["solution"]) for game in games]),
        "distinct_solutions": len({game["solution"] for game in games}),
        "distinct_skeletons": len({game["skeleton"] for game in games}),
        "verbs": dict(Counter(verb for game in games for verb in game["skeleton"]).most_common()),
        "objective_words": describe([game["objective_words"] for game in games]),
        "rooms": describe([game["rooms"] for game in games]),
        "doors": describe([game["doors"] for game in games]),
        "objects": describe([game["objects"] for game in games]),
    }
    del summary["objective_words"]["counts"]

    for key in ["room_names", "door_names", "object_names"]:
        summary[key] = count_names(games, key)

    if train_games is not None:
        train_solutions = {game["solution"] for game in train_games}
        train_skeletons = {game["skeleton"] for game in train_games}
        summary["games_with_solution_seen_in_train"] = sum(game["solution"] in train_solutions for game in games)
        summary["games_with_skeleton_seen_in_train"] = sum(game["skeleton"] in train_skeletons for game in games)
        for key in ["room_names", "door_names", "object_names"]:
            train_names = count_names(train_games, key)
            summary[f"{key}_not_in_train"] = [name for name in summary[key] if name not in train_names]
    return summary


def write_summary(name, generation=None):
    """Read every game of data/<name>/ and write data/<name>/summary.json."""
    folder = DATA_FOLDER / name
    summary_file = folder / "summary.json"

    if generation is None and summary_file.exists():
        generation = json.loads(summary_file.read_text()).get("generation")

    games = {split: [read_game(f) for f in sorted((folder / split).glob("*.json"))] for split in SPLITS}
    unwinnable = {split: sorted(f.stem for f in (folder / "unwinnable" / split).glob("*.z8")) for split in SPLITS}
    summary = {
        "name": name,
        "generation": generation,
        "unwinnable_games": {split: ids for split, ids in unwinnable.items() if ids},
        "splits": {
            split: summarize_split(games[split], None if split == "train" else games["train"])
            for split in SPLITS if games[split]
        },
    }

    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Summary written to {summary_file}")
    return summary


def recorded_seeds(name):
    """(first_seed, test_first_seed) recorded in the summary of a dataset, or None."""
    summary_file = DATA_FOLDER / name / "summary.json"
    if not summary_file.exists():
        return None
    parameters = (json.loads(summary_file.read_text()).get("generation") or {}).get("parameters") or {}
    return parameters.get("first_seed", 0), parameters.get("test_first_seed")


def used_seed_ranges(exclude=None):
    """(first, last, dataset, split) of every split of every dataset, archived ones included."""
    ranges = []
    for summary_file in DATA_FOLDER.rglob("summary.json"):
        dataset = summary_file.parent.name
        if dataset == exclude:
            continue
        for split, summary in json.loads(summary_file.read_text())["splits"].items():
            if summary.get("seeds"):
                ranges.append((*summary["seeds"], dataset, split))
    return ranges


def overlaps(first, last, low, high):
    return not (last < low or first > high)


def draw_first_seed(count, also_avoid=()):
    """Random first seed whose `count` seeds are used by no dataset and avoid the ranges of `also_avoid`."""
    avoid = [(low, high) for low, high, _, _ in used_seed_ranges()] + list(also_avoid)
    while True:
        first = random.randrange(MAX_FIRST_SEED)
        if not any(overlaps(first, first + count - 1, low, high) for low, high in avoid):
            return first


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--name", help="dataset name: games go to data/<name>/ (default: the mode)")
    common.add_argument("--train", type=int, default=500, help="number of training games")
    common.add_argument("--val", type=int, default=50, help="number of validation games")
    common.add_argument("--test", type=int, default=100, help="number of test games")
    common.add_argument("--overwrite", action="store_true", help="allow generating into an existing dataset folder")
    common.add_argument("--first-seed", type=int, default=None,
                        help="seed of the first game; the next ones follow it (default: drawn at random, away from "
                             "the seeds of the existing datasets; with --overwrite, the dataset's recorded first seed)")
    common.add_argument("--test-first-seed", type=int, default=None,
                        help="seed of the first test game, independently of the train and val seeds. Give the same "
                             "value to several datasets to test them on the same worlds (default: the test follows "
                             "the val)")

    parser = argparse.ArgumentParser(description="Generate the train / val / test games of a dataset.")
    modes = parser.add_subparsers(dest="mode", required=True)

    simple = modes.add_parser("simple", parents=[common], help="tw-simple games (level 1)")
    simple.add_argument("--goal", default="detailed", choices=["detailed", "brief", "none"])
    simple.add_argument("--rewards", default="dense", choices=["dense", "balanced", "sparse"])

    custom = modes.add_parser("custom", parents=[common], help="tw-make custom games (level 2)")
    custom.add_argument("--world-size", type=int, default=5, help="number of rooms")
    custom.add_argument("--nb-objects", type=int, default=10, help="number of objects")
    custom.add_argument("--quest-length", type=int, default=5,
                        help="number of actions needed to win (shorthand for min = max)")
    custom.add_argument("--quest-min-length", type=int, default=None,
                        help="minimum number of actions needed to win (default: --quest-length)")
    custom.add_argument("--quest-max-length", type=int, default=None,
                        help="maximum number of actions needed to win (default: --quest-length)")
    custom.add_argument("--quest-breadth", type=int, default=1, help="number of subquests (1 = linear quest)")
    custom.add_argument("--goal", default="detailed", choices=["detailed", "brief"],
                        help="objective shown to the player: every step of the quest, or only its last action")
    custom.add_argument("--vocabulary", default="house", choices=sorted(VOCABULARIES),
                        help="house: TextWorld's names. novel: rooms, containers, supporters, objects, food and key "
                             "prefixes replaced by words absent from the house grammar (src/project/novel_vocabulary.twg)")

    summary = modes.add_parser("summary", help="only rebuild data/<name>/summary.json from the existing games")
    summary.add_argument("--name", required=True)

    args = parser.parse_args()
    args.name = args.name or args.mode

    if args.mode == "custom":
        if args.quest_min_length is None:
            args.quest_min_length = args.quest_length
        if args.quest_max_length is None:
            args.quest_max_length = args.quest_length
        if args.quest_min_length > args.quest_max_length:
            parser.error("--quest-min-length must not be greater than --quest-max-length")
    return args


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "summary":
        write_summary(args.name)
        raise SystemExit

    dataset_folder = DATA_FOLDER / args.name
    if dataset_folder.exists() and any(dataset_folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"{dataset_folder} already exists: choose another --name or pass --overwrite.")

    recorded = recorded_seeds(args.name)
    if recorded is not None:
        if args.first_seed is None:
            args.first_seed = recorded[0]
        if args.test_first_seed is None:
            args.test_first_seed = recorded[1]

    if args.test_first_seed is not None:
        test_last = args.test_first_seed + args.test - 1
        clashes = [f"{dataset}/{split} ({low}-{high})" for low, high, dataset, split in used_seed_ranges(exclude=args.name)
                   if split != "test" and args.test > 0 and overlaps(args.test_first_seed, test_last, low, high)]
        if clashes:
            raise SystemExit(f"Test seeds {args.test_first_seed}-{test_last} are training seeds of: {', '.join(clashes)}. "
                             "Choose another --test-first-seed.")

    if args.first_seed is None:
        if args.test_first_seed is None:
            args.first_seed = draw_first_seed(args.train + args.val + args.test)
        elif args.train + args.val > 0:
            test_range = (args.test_first_seed, args.test_first_seed + args.test - 1)
            args.first_seed = draw_first_seed(args.train + args.val, also_avoid=[test_range])
        else:
            args.first_seed = args.test_first_seed

    val_start = args.first_seed + args.train
    test_start = args.test_first_seed if args.test_first_seed is not None else val_start + args.val
    seeds = {
        "train": range(args.first_seed, val_start),
        "val": range(val_start, val_start + args.val),
        "test": range(test_start, test_start + args.test),
    }
    for split in SPLITS:
        if seeds[split]:
            print(f"{split}: seeds {seeds[split].start} to {seeds[split].stop - 1}", flush=True)
    failed = {split: generate_split(split, seeds[split], args) for split in SPLITS}

    write_summary(args.name, generation={
        "date": datetime.now().isoformat(timespec="seconds"),
        "textworld_version": version("textworld"),
        "parameters": vars(args),
        "failed_seeds": failed,
    })
