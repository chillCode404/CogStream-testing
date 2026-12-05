"""Evaluate historical QA retrieval on CogStream reference answers."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

# Support both direct script execution and python -m evaluate.retrieval_eval.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate.qa_retrieval.cogstream import BGE_MODEL, BGE_REVISION, BGEEncoder, make_retriever
from evaluate.qa_retrieval.dataset import dialogue_paths, load_dialogue


CUTOFFS = (1, 3, 5, 10)


def score_turn(ranked_ids, gold_ids, history_length):
    gold = set(gold_ids)
    scores = {}
    for k in CUTOFFS:
        matches = len(gold.intersection(ranked_ids[:k]))
        scores[str(k)] = {
            "recall": matches / len(gold) if gold else None,
            "complete_support": float(matches == len(gold)) if gold else None,
            "precision": matches / min(k, history_length) if history_length else None,
        }
    return scores


def evaluate_dialogue(dialogue, retriever):
    turns = dialogue.turns
    reference_history = [turn.to_history(turn.reference_answer) for turn in turns[:-1]]
    prime = getattr(retriever, "prime", None)
    if prime is not None:
        prime([turn.query for turn in turns[1:]], reference_history)
    predictions = []
    for turn in turns:
        turn_id = turn.query.turn_id
        hits = retriever.retrieve(turn.query, reference_history[:turn_id], max(CUTOFFS))
        predictions.append(
            {
                "video_id": dialogue.video_id,
                "chain_index": dialogue.chain_index,
                "turn_id": turn_id,
                "question": turn.query.question,
                "gold_ids": list(turn.gold_ids),
                "ranked_hits": [asdict(hit) for hit in hits],
                "metrics_at_k": score_turn([hit.turn_id for hit in hits], turn.gold_ids, turn_id),
            }
        )
    return predictions


def summarize(predictions):
    metrics = {}
    for k in CUTOFFS:
        at_k = [row["metrics_at_k"][str(k)] for row in predictions]
        for name in ("recall", "complete_support", "precision"):
            eligible = [row[name] for row in at_k if row[name] is not None]
            metrics[f"{name}@{k}"] = mean(eligible) if eligible else None
    return {
        "videos": len({row["video_id"] for row in predictions}),
        "turns": len(predictions),
        "turns_with_history": sum(row["turn_id"] > 0 for row in predictions),
        "turns_with_support": sum(bool(row["gold_ids"]) for row in predictions),
        "metrics": metrics,
    }


def evaluate_method(method, dialogues, args, output_dir):
    if method == "dense":
        encoder = BGEEncoder(args.qa_embedding_device)

        def new_retriever():
            return make_retriever("dense", encoder)

        metadata = {
            "encoder": BGE_MODEL,
            "encoder_revision": BGE_REVISION,
            "embedding_device": args.qa_embedding_device,
        }
    else:
        from evaluate.qa_retrieval.hdr import load_hdr_retriever

        retriever = load_hdr_retriever(args.model_path, args.hdr_adapter)

        def new_retriever():
            return retriever

        metadata = {
            "model_path": str(args.model_path),
            "hdr_adapter": str(args.hdr_adapter),
            "device": "cuda",
            "ranking": "selector output order",
        }

    predictions = []
    for index, dialogue in enumerate(dialogues, start=1):
        predictions.extend(evaluate_dialogue(dialogue, new_retriever()))
        if args.qa_retriever != "dense" and (index % 10 == 0 or index == len(dialogues)):
            print(f"{method}: {index}/{len(dialogues)} videos", flush=True)

    summary = {"history": "reference", **metadata, **summarize(predictions)}
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_name, data in (("retrieval_predictions.json", predictions), ("retrieval_summary.json", summary)):
        (output_dir / file_name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query_dir", required=True, help="Path to Test_dataset/QA_Dataset")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--video-id", action="append", help="Restrict to this video ID. Repeat as needed.")
    parser.add_argument("--qa-retriever", choices=("dense", "hdr", "both"), default="dense")
    parser.add_argument("--qa-embedding-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model-path", type=Path, help="Local VideoLLaMA3 model directory for HDR.")
    parser.add_argument("--hdr-adapter", type=Path, help="Local Stage 1 LoRA checkpoint for HDR.")
    args = parser.parse_args()
    if args.qa_retriever != "dense" and not (args.model_path and args.hdr_adapter):
        parser.error("HDR requires --model-path and --hdr-adapter")

    output_dir = Path(args.output_dir)
    try:
        dialogues = [load_dialogue(path) for path in dialogue_paths(args.query_dir, args.video_id)]
        if args.qa_retriever == "both":
            summary = {
                method: evaluate_method(method, dialogues, args, output_dir / method)
                for method in ("dense", "hdr")
            }
            pending = output_dir / ".comparison_summary.json.tmp"
            pending.write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            pending.replace(output_dir / "comparison_summary.json")
        else:
            summary = evaluate_method(args.qa_retriever, dialogues, args, output_dir)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
