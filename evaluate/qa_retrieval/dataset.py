import json
import math
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .types import HistoryTurn, RetrievalQuery


@dataclass(frozen=True)
class DialogueTurn:
    query: RetrievalQuery
    reference_answer: str
    segment_time_s: float
    relevance: tuple[int, ...]

    @property
    def gold_ids(self) -> tuple[int, ...]:
        return tuple(index for index, value in enumerate(self.relevance) if value)

    def to_history(self, answer: str) -> HistoryTurn:
        return HistoryTurn(self.query.turn_id, self.query.question, answer, self.query.event_time_s)


@dataclass(frozen=True)
class Dialogue:
    video_id: str
    chain_index: int
    turns: tuple[DialogueTurn, ...]


def dialogue_paths(query_dir: str, video_ids: list[str] | None = None) -> list[Path]:
    directory = Path(query_dir)
    if not directory.is_dir():
        raise ValueError(f"QA directory does not exist: {directory}")
    paths = sorted(path for path in directory.glob("*.json") if path.is_file())
    if video_ids:
        by_id = {path.stem: path for path in paths}
        missing = sorted(set(video_ids) - by_id.keys())
        if missing:
            raise ValueError(f"No QA JSON in {directory} for: {', '.join(missing)}")
        paths = [by_id[video_id] for video_id in dict.fromkeys(video_ids)]
    if not paths:
        raise ValueError(f"No QA JSON files in {directory}")
    return paths


def _read_array(value, field):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{field} is not a valid JSON array") from error
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def _read_time(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _load_turn(row, turn_id):
    question, answer, info = row["Q"], row["A"], row["info"]
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("Q and A must be strings")
    if "ID" in info and (type(info["ID"]) is not int or info["ID"] != turn_id):
        raise ValueError(f"info.ID {info['ID']!r} does not match turn position {turn_id}")
    relevance = _read_array(info["relevance"], "info.relevance")
    if len(relevance) != turn_id or any(type(value) is not int or value not in (0, 1) for value in relevance):
        raise ValueError(f"info.relevance must contain {turn_id} binary integers")
    if "COR" in info:
        support = _read_array(info["COR"], "info.COR")
        expected = [index for index, value in enumerate(relevance) if value]
        if any(type(value) is not int for value in support) or sorted(support) != expected:
            raise ValueError("info.COR must list the same support IDs as info.relevance")

    event_time = _read_time(info["Event_Time"], "info.Event_Time")
    segment_time = _read_time(row["T"], "T")
    return DialogueTurn(RetrievalQuery(turn_id, question, event_time), answer, segment_time, tuple(relevance))


def load_dialogue(path: Path) -> Dialogue:
    try:
        with path.open(encoding="utf-8") as file:
            chains = json.load(file)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(chains, list) or not chains or not isinstance(chains[0], list) or not chains[0]:
        raise ValueError(f"{path}: expected a nonempty first dialogue chain")

    turns = []
    for turn_id, row in enumerate(chains[0]):
        try:
            turns.append(_load_turn(row, turn_id))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: turn {turn_id}: {error}") from error
    return Dialogue(path.stem, 0, tuple(turns))


def align_segments(dialogue: Dialogue, video_dir: str) -> list[tuple[Path, tuple[DialogueTurn, ...]]]:
    times = [turn.query.event_time_s for turn in dialogue.turns]
    if times != sorted(times):
        raise ValueError(f"{dialogue.video_id}: info.Event_Time must be nondecreasing")
    groups = [tuple(group) for _, group in groupby(dialogue.turns, key=lambda turn: turn.query.event_time_s)]

    folder = Path(video_dir) / dialogue.video_id
    if not folder.is_dir():
        raise ValueError(f"{dialogue.video_id}: missing video segment directory {folder}")
    pattern = re.compile(r".+_segment_(\d+)\.mp4")
    numbered = []
    for path in folder.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            numbered.append((int(match[1]), path))
        elif path.suffix.lower() == ".mp4":
            raise ValueError(f"{dialogue.video_id}: unexpected segment filename {path.name}")
    numbered.sort()
    numbers = [number for number, _ in numbered]
    expected = list(range(1, len(groups) + 1))
    if numbers != expected:
        raise ValueError(f"{dialogue.video_id}: expected segment IDs {expected} for event-time groups, found {numbers}")
    return [(path, group) for (_, path), group in zip(numbered, groups)]
