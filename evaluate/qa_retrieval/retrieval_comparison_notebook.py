# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26.0", "altair>=5.5,<7"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="CogStream retrieval comparison")


@app.cell
def _():
    import json
    from collections import Counter
    from pathlib import Path
    from statistics import mean
    from typing import NamedTuple

    import altair as alt
    import marimo as mo

    return Counter, NamedTuple, Path, alt, json, mean, mo


@app.cell
def _(Path, alt, mo):
    cutoffs = (1, 3, 5, 10)
    repo = Path(mo.notebook_location()).resolve().parents[1]
    result_root = repo / "results" / "QA_only_comp"
    saved_runs = sorted(result_root.glob("*/comparison_summary.json"))
    default_results = saved_runs[-1].parent if saved_runs else result_root
    run_folder = mo.ui.text(value=str(default_results), label="Saved run folder", full_width=True)
    cutoff_control = mo.ui.dropdown(
        {f"K = {k}": k for k in cutoffs}, value="K = 5", label="Retrieval cutoff"
    )
    method_colors = alt.Scale(domain=["HDR", "Dense"], range=["#a95029", "#16767b"])
    mo.vstack([
        mo.md("# CogStream historical QA retrieval"),
        mo.md("Text-only comparison using the same reference-answer history for HDR and dense."),
        run_folder,
        cutoff_control,
    ])
    return cutoff_control, cutoffs, method_colors, run_folder


@app.cell
def _(NamedTuple):
    class PairedTurn(NamedTuple):
        history_length: int
        gold_ids: frozenset[int]
        hdr: tuple[int, ...]
        dense: tuple[int, ...]

    class TurnAtCutoff(NamedTuple):
        history_length: int
        annotated_total: int
        hdr_returned: int
        dense_returned: int
        hdr_supports: int
        dense_supports: int
        dense_truncated_supports: int

    def percent(numerator, denominator=1):
        return f"{numerator / denominator:.2%}" if denominator else "–"

    return PairedTurn, TurnAtCutoff, percent


@app.cell
def _(PairedTurn, Path, json, mo, run_folder):
    folder = Path(run_folder.value).expanduser().resolve()
    paths = {
        "summary": folder / "comparison_summary.json",
        "HDR": folder / "hdr" / "retrieval_predictions.json",
        "Dense": folder / "dense" / "retrieval_predictions.json",
    }
    mo.stop(
        any(not path.is_file() for path in paths.values()),
        mo.callout(mo.md("Choose a folder with `comparison_summary.json` and both methods' `retrieval_predictions.json`.")),
    )
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))

    def indexed_predictions(path):
        rows = json.loads(path.read_text(encoding="utf-8"))
        indexed = {(row["video_id"], row["chain_index"], row["turn_id"]): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate question keys in {path}.")
        return indexed

    hdr = indexed_predictions(paths["HDR"])
    dense = indexed_predictions(paths["Dense"])
    mo.stop(not hdr or hdr.keys() != dense.keys(), mo.callout(mo.md("HDR and dense must contain the same question keys.")))
    paired_turns = []
    for key, hdr_row in hdr.items():
        dense_row = dense[key]
        gold_ids = frozenset(hdr_row["gold_ids"])
        if gold_ids != frozenset(dense_row["gold_ids"]) or hdr_row["question"] != dense_row["question"]:
            raise ValueError(f"Mismatched question or annotations for {key}.")
        history_length = key[2]
        hdr_ids = tuple(hit["turn_id"] for hit in hdr_row["ranked_hits"])
        dense_ids = tuple(hit["turn_id"] for hit in dense_row["ranked_hits"])
        if len(hdr_ids) != len(set(hdr_ids)) or len(dense_ids) != len(set(dense_ids)):
            raise ValueError(f"Duplicate retrieved turn IDs for {key}.")
        if any(not 0 <= turn_id < history_length for turn_id in gold_ids.union(hdr_ids, dense_ids)):
            raise ValueError(f"A turn ID falls outside the available history for {key}.")
        paired_turns.append(PairedTurn(history_length, gold_ids, hdr_ids, dense_ids))

    videos = len({key[0] for key in hdr})
    with_history = sum(turn.history_length > 0 for turn in paired_turns)
    with_support = sum(bool(turn.gold_ids) for turn in paired_turns)
    for method_key in ("hdr", "dense"):
        metadata = summary[method_key]
        if (metadata["videos"], metadata["turns"], metadata["turns_with_history"], metadata["turns_with_support"]) != (
            videos, len(paired_turns), with_history, with_support,
        ):
            raise ValueError(f"The {method_key} summary and prediction counts differ.")
    mo.md(
        f"**{videos:,} videos** · **{len(paired_turns):,} paired questions** · "
        f"**{with_history:,} with history** · **{with_support:,} with annotated support**"
    )
    return paired_turns, summary, with_history


@app.cell
def _(alt, cutoffs, method_colors, mo, percent, summary):
    scores = []
    score_series = []
    metric_labels = {"recall": "Recall", "complete_support": "Complete support", "precision": "Precision"}
    for k in cutoffs:
        row = {"K": k}
        for metric_key, label in metric_labels.items():
            for summary_key, method_label in (("hdr", "HDR"), ("dense", "Dense")):
                value = summary[summary_key]["metrics"][f"{metric_key}@{k}"]
                row[f"{label} {method_label}"] = percent(value) if value is not None else "–"
                score_series.append({"K": k, "Metric": label, "Method": method_label, "Score": value})
        scores.append(row)
    trend = (
        alt.Chart(alt.Data(values=score_series))
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("K:O", title="K"),
            y=alt.Y("Score:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            color=alt.Color("Method:N", scale=method_colors, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Method:N", "K:O", "Metric:N", alt.Tooltip("Score:Q", format=".2%")],
        )
        .properties(width=175, height=165)
        .facet(column=alt.Column("Metric:N", sort=list(metric_labels.values()), title=None))
    )
    mo.vstack([
        mo.md("## Retrieval scores by cutoff"),
        mo.ui.table(scores, selection=None, show_column_summaries=False, pagination=False),
        mo.as_html(trend),
        mo.md("Recall and complete support average over questions with annotated support. The benchmark precision averages over questions with history and uses the available slots up to K."),
    ])
    return


@app.cell
def _(TurnAtCutoff, cutoff_control, paired_turns):
    cutoff = cutoff_control.value
    turns_at_cutoff = []
    for turn in paired_turns:
        hdr_hits = turn.hdr[:cutoff]
        dense_hits = turn.dense[:cutoff]
        turns_at_cutoff.append(TurnAtCutoff(
            turn.history_length,
            len(turn.gold_ids),
            len(hdr_hits),
            len(dense_hits),
            len(turn.gold_ids.intersection(hdr_hits)),
            len(turn.gold_ids.intersection(dense_hits)),
            len(turn.gold_ids.intersection(dense_hits[:len(hdr_hits)])),
        ))
    annotated_turns = [turn for turn in turns_at_cutoff if turn.annotated_total]
    return annotated_turns, cutoff, turns_at_cutoff


@app.cell
def _(mo):
    include_no_support = mo.ui.checkbox(label="Include questions with no annotated support")
    mo.vstack([mo.md("## Annotated supports found per question"), include_no_support])
    return (include_no_support,)


@app.cell
def _(Counter, alt, annotated_turns, cutoff, include_no_support, mo, turns_at_cutoff):
    matrix_turns = turns_at_cutoff if include_no_support.value else annotated_turns
    matrix_counts = Counter((turn.hdr_supports, turn.dense_supports) for turn in matrix_turns)
    matrix_cells = [
        {"HDR supports": h, "Dense supports": d, "Questions": matrix_counts[h, d]}
        for h in range(cutoff + 1) for d in range(cutoff + 1)
    ]
    highest = max(matrix_counts.values(), default=1)
    axes = alt.Chart(alt.Data(values=matrix_cells)).encode(
        x=alt.X("Dense supports:O", title="Annotated supports found by dense"),
        y=alt.Y("HDR supports:O", title="Annotated supports found by HDR", sort="descending"),
        tooltip=["HDR supports:O", "Dense supports:O", alt.Tooltip("Questions:Q", format=",")],
    )
    tiles = axes.mark_rect(stroke="white").encode(
        color=alt.Color("Questions:Q", scale=alt.Scale(type="sqrt", scheme="tealblues")),
    )
    numbers = axes.transform_filter(alt.datum.Questions > 0).mark_text(fontSize=12).encode(
        text=alt.Text("Questions:Q", format=","),
        color=alt.condition(alt.datum.Questions > highest * 0.44, alt.value("white"), alt.value("#173641")),
    )
    dense_wins = sum(count for (h, d), count in matrix_counts.items() if d > h)
    hdr_wins = sum(count for (h, d), count in matrix_counts.items() if h > d)
    ties = sum(matrix_counts[n, n] for n in range(cutoff + 1))
    mo.vstack([
        mo.md(f"At **K = {cutoff}**, dense found more on **{dense_wins:,}** questions, HDR on **{hdr_wins:,}**, and **{ties:,}** tied."),
        mo.as_html((tiles + numbers).properties(width=420, height=335)),
    ])
    return


@app.cell
def _(turns_at_cutoff):
    candidates = sum(turn.history_length for turn in turns_at_cutoff)
    annotated = sum(turn.annotated_total for turn in turns_at_cutoff)
    retrieved = {
        "HDR": (sum(turn.hdr_returned for turn in turns_at_cutoff), sum(turn.hdr_supports for turn in turns_at_cutoff)),
        "Dense": (sum(turn.dense_returned for turn in turns_at_cutoff), sum(turn.dense_supports for turn in turns_at_cutoff)),
    }
    return annotated, candidates, retrieved


@app.cell
def _(alt, cutoff, mo, percent, retrieved, with_history):
    returned_table = []
    returned_mix = []
    for method, (total, support) in retrieved.items():
        returned_table.append({
            "Method": method,
            "Returned turns": total,
            "Annotated supports": support,
            "Support share": percent(support, total),
            "Mean turns returned per question with history": f"{total / with_history:.2f}" if with_history else "–",
        })
        if total:
            returned_mix.extend(
                {"Method": method, "Annotation": label, "Turns": count, "Share": count / total}
                for label, count in (("Annotated support", support), ("Unmarked", total - support))
            )
    mix_chart = (
        alt.Chart(alt.Data(values=returned_mix)).mark_bar(size=25)
        .encode(
            x=alt.X("Share:Q", stack="zero", title="Share of returned turns", axis=alt.Axis(format=".0%")),
            y=alt.Y("Method:N", sort=["HDR", "Dense"], title=None),
            color=alt.Color("Annotation:N", title=None, scale=alt.Scale(
                domain=["Annotated support", "Unmarked"], range=["#16767b", "#d6e4e7"],
            ), legend=alt.Legend(orient="bottom")),
            order=alt.Order("Annotation:N"),
            tooltip=["Method:N", "Annotation:N", alt.Tooltip("Turns:Q", format=","), alt.Tooltip("Share:Q", format=".2%")],
        )
        .properties(width=420, height=88)
    )
    mo.vstack([
        mo.md(f"## Share of returned QA marked as support at K = {cutoff}"),
        mo.as_html(mix_chart),
        mo.ui.table(returned_table, selection=None, show_column_summaries=False, pagination=False),
        mo.md("The denominator is the total number of returned turns. Unused slots contribute nothing to this share."),
    ])
    return


@app.cell
def _(alt, annotated_turns, cutoff, mean, mo, percent):
    truncation_rows = []
    truncation_series = []
    options = ("HDR", "Dense at K", "Dense with HDR's count")
    for name, field in zip(options, ("hdr_supports", "dense_supports", "dense_truncated_supports")):
        counts = [(getattr(turn, field), turn.annotated_total) for turn in annotated_turns]
        if counts:
            recall = mean(found / total for found, total in counts)
            complete = mean(found == total for found, total in counts)
        else:
            recall = complete = None
        truncation_rows.append({
            "Method": name,
            "Recall": percent(recall) if recall is not None else "–",
            "Complete support": percent(complete) if complete is not None else "–",
        })
        truncation_series.extend([
            {"Method": name, "Metric": "Recall", "Score": recall},
            {"Method": name, "Metric": "Complete support", "Score": complete},
        ])
    truncation_chart = (
        alt.Chart(alt.Data(values=truncation_series)).mark_bar(size=19)
        .encode(
            x=alt.X("Score:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            y=alt.Y("Method:N", title=None, sort=list(options)),
            color=alt.Color("Method:N", legend=None, scale=alt.Scale(
                domain=list(options), range=["#a95029", "#16767b", "#7aa5a7"],
            )),
            tooltip=["Method:N", "Metric:N", alt.Tooltip("Score:Q", format=".2%")],
        )
        .properties(width=370, height=105)
        .facet(row=alt.Row("Metric:N", sort=["Recall", "Complete support"], title=None, header=alt.Header(labelAngle=0)))
    )
    mo.vstack([
        mo.md(f"## Truncate dense to HDR’s selection count at K = {cutoff}"),
        mo.md("For each question, keep only as many of dense’s top-ranked turns as HDR returned for that question. Both scores use questions with annotated support."),
        mo.as_html(truncation_chart),
        mo.ui.table(truncation_rows, selection=None, show_column_summaries=False, pagination=False),
    ])
    return


@app.cell
def _(alt, annotated, candidates, cutoff, mo, percent, retrieved):
    pooled_scores = []
    decisions = []
    for decision_method, (selected_total, tp) in retrieved.items():
        fp = selected_total - tp
        fn = annotated - tp
        tn = candidates - tp - fp - fn
        pooled_scores.append({
            "Method": decision_method,
            "Accuracy": percent(tp + tn, candidates),
            "Precision": percent(tp, tp + fp),
            "Recall": percent(tp, tp + fn),
            "F1": percent(2 * tp, 2 * tp + fp + fn),
        })
        decisions.extend(
            {"Method": decision_method, "Annotated support": gold, "Retrieved": chosen, "Outcome": outcome, "Pairs": count}
            for gold, chosen, outcome, count in (
                ("Yes", "Yes", "Support retrieved", tp),
                ("No", "Yes", "Unmarked turn retrieved", fp),
                ("Yes", "No", "Support missed", fn),
                ("No", "No", "Unmarked turn skipped", tn),
            )
        )
    grid = alt.Chart(alt.Data(values=decisions)).encode(
        x=alt.X("Retrieved:N", sort=["Yes", "No"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Annotated support:N", sort=["Yes", "No"]),
        tooltip=["Method:N", "Outcome:N", alt.Tooltip("Pairs:Q", format=",")],
    )
    squares = grid.mark_rect(stroke="white").encode(
        color=alt.Color("Pairs:Q", scale=alt.Scale(type="sqrt", scheme="tealblues")),
    )
    decision_labels = grid.mark_text(fontSize=14).encode(
        text=alt.Text("Pairs:Q", format=","),
        color=alt.condition(alt.datum.Pairs > max(row["Pairs"] for row in decisions) * 0.44, alt.value("white"), alt.value("#173641")),
    )
    decision_chart = (squares + decision_labels).properties(width=180, height=135).facet(
        column=alt.Column("Method:N", title=None, sort=["HDR", "Dense"]),
    )
    mo.vstack([
        mo.md(f"## Earlier-turn decisions at K = {cutoff}"),
        mo.md(f"Each method makes **{candidates:,}** decisions, one for every current question paired with an earlier turn. Accuracy counts all pairs, so questions with more history contribute more decisions."),
        mo.as_html(decision_chart),
        mo.ui.table(pooled_scores, selection=None, show_column_summaries=False, pagination=False),
    ])
    return


if __name__ == "__main__":
    app.run()
