"""Prepare the spacing-exp2 inputs that every downstream step reads.

Two outputs from one DataShop-style transaction export:

1. ``<out_dir>/questions/<Course>.jsonl`` -- one record per question, all four
   formats, with the q-group's MCQ stem and distractors attached so a fill-in
   or short-answer item can be scored against its MCQ's candidate answers.
   Every response to the question is attached under "responses", keyed by
   transaction id, each carrying the text students typed, the recorded outcome
   and the grader flag. That is everything the scoring scripts need, so they
   read only this file.
2. ``<out_dir>/tx_prepared.txt`` -- the transaction table with derived columns
   (course-scoped student id, integer outcome, grader flags, and transaction
   IDs). No row is dropped; judgments are flags. Needed only for student
   models, which also want the student, session and timing columns.

Usage:
    python scripts/prepare/prepare_inputs.py <transactions.txt> <out_dir>
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_frames import normalize


def extract_questions(trans_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Extract questions from a DataFrame and return them in a dictionary.
    """
    key_cols = ["CF (Question ID)", "CF (Question Type)", "CF (Full Problem Name)",
                "CF (Correct Answer Options)", "Level (Course)", "Problem Name", "Step Name",
                "CF (Topic Text)", "CF (Question Group)"]
    mcq_cols = ["CF (Answer Options)"]
    new_cols = ["id", "type", "question", "answers",
                "ds-course", "ds-problem-name", "ds-step-name",
                "standard", "q-group"]

    # Keyed by transaction id so a response can still be traced back to its row.
    # int/bool rather than the numpy scalars, which do not survive to_json.
    response_df = trans_df.groupby("CF (Question ID)").apply(
        lambda x: {t: {"input": i, "outcome": int(o), "grader-disagrees": bool(g)}
                   for t, i, o, g in zip(x["CF (Transaction ID)"], x["Input"],
                                         x["Outcome"], x["CF (Grader Disagrees)"], strict=True)})
    response_df.name = "responses"

    distractor_df = None
    questions = {}
    # MCQ first, because the other formats borrow its stem and distractors.
    for q_type in ["Multiple Choice", "Fill in Blank", "Short Answer", "True or False"]:
        mask = trans_df["CF (Question Type)"].eq(q_type)
        df = trans_df.loc[mask, key_cols + mcq_cols]
        df = df.rename(columns=dict(zip(key_cols, new_cols, strict=True)))
        df = df.drop_duplicates(subset=["id"], ignore_index=True)

        # Strip only. `.str.capitalize()` lowercases everything after the first
        # character ("H2O" -> "h2o", "Earth" -> "earth") on 1,586 of 7,069 stems.
        df["question"] = df["question"].str.strip()

        if q_type == "Multiple Choice":
            df["choices"] = df["CF (Answer Options)"].str.split("|")
            df["choices"] = df["choices"].apply(
                lambda choices: [{"label": chr(ord("a") + idx), "text": chc.strip()} for idx, chc in enumerate(choices)])

            def get_ans_choice(row):
                # Compared on the normalized form. Several choices can match when
                # the export collapsed distinct options into one string.
                answer, choices = normalize(row["answers"]), row["choices"]
                return [choice for choice in choices if normalize(choice["text"]) == answer]

            def get_distractors(row):
                # Authored order, stably deduplicated on the normalized form:
                # 8 MCQs repeat an option string and 6 repeat the key text.
                answer, choices = normalize(row["answers"]), row["choices"]
                seen, distractors = set(), []
                for choice in choices:
                    key = normalize(choice["text"])
                    if key and key != answer and key not in seen:
                        seen.add(key)
                        distractors.append(choice["text"])
                return distractors

            # Distractors first: get_distractors reads the key as a string, and the
            # next line replaces "answers" with the matching choice dicts.
            distractor_df = pd.DataFrame({"q-group": df["q-group"],
                                          "distractor-stem": df["question"],
                                          "distractors": df.apply(get_distractors, axis=1)}).set_index("q-group")
            df["answers"] = df.apply(get_ans_choice, axis=1) # a list of dictionaries with "label" and "text" keys
            assert df["answers"].str.len().gt(0).all(), "an MCQ's correct answer matches none of its choices"

            df["question"] = df.apply(lambda row: {"stem": row["question"], "choices": row["choices"]}, axis=1)
            df = df.drop(columns=["choices"])
        else:
            df["answers"] = df["answers"].str.split("|").apply(lambda x: [{"text": item.strip()} for item in x if item.strip()])
            df["question"] = df["question"].apply(lambda s: {"stem": s})

        df = df.drop(columns=mcq_cols)

        # Questions without an MCQ sibling are kept with an empty distractor list:
        # their correct / give-up / blank encounters are still scored, only their
        # substantive errors are not. True/false never uses distractors.
        assert distractor_df is not None, "MCQs must be processed before other formats"
        df["has-mcq"] = df["q-group"].isin(distractor_df.index)
        if q_type == "True or False":
            df["distractor-stem"] = ""
            df["distractors"] = [[] for _ in range(len(df))]
        else:
            df = df.join(distractor_df, on="q-group", how="left")
            df["distractor-stem"] = df["distractor-stem"].fillna("")
            df["distractors"] = df["distractors"].apply(lambda d: d if isinstance(d, list) else [])

        # 9 fill-in / short-answer items accept a string that is one of their
        # MCQ's distractors (key "6", distractors "5", "6", "8"): the sibling asks a different fact than its MCQ.
        df["answer-collides-with-distractors"] = [
            any(normalize(d) in {normalize(a["text"]) for a in answers} for d in distractors)
            for answers, distractors in zip(df["answers"], df["distractors"], strict=True)
        ]

        # Join with the responses for each question
        df = df.join(response_df, on="id", how="left")

        assert df.notna().all().all(), f"NaN values found in {q_type} DataFrame"

        questions[q_type] = df

    return questions


def prepare_transactions(trans_path: str) -> pd.DataFrame:
    # keep_default_na=False: pandas would otherwise read student responses such as
    # "None", "NA" or "null" as missing, which turns a real answer into a blank.
    trans_df = pd.read_csv(trans_path, sep="\t", dtype=str, keep_default_na=False)
    trans_df = trans_df.apply(lambda col: col.str.strip())

    trans_df["Time"] = pd.to_datetime(pd.to_numeric(trans_df["Time"]), unit="ms")
    trans_df["Problem Start Time"] = pd.to_datetime(pd.to_numeric(trans_df["Problem Start Time"]), unit="ms")

    # A few students appear in multiple courses, so we need to make the student ID unique by course.
    trans_df["Anon Student Id"] = trans_df["Level (Course)"] + ": " + trans_df["Anon Student Id"]

    # Encode the outcome
    trans_df["Outcome"] = trans_df["Outcome"].map({"CORRECT": 1, "INCORRECT": 0}).astype(int)

    # Fix the erroneous answer options for one FIB question
    mask = trans_df["CF (Question ID)"].eq("fib-353")
    trans_df.loc[mask, "CF (Correct Answer Options)"] = "natural selection"

    # In 147 cases, students' input matches one of the answers, but the outcome is still marked as incorrect.
    # These are not grader errors: 90 are MCQs whose options collapsed into one string when the export
    # stripped sub/superscripts (the student picked a different option), 41 are one true/false item whose
    # key changed, and 16 are free-text. The outcome is left as recorded and flagged.
    tokens = trans_df["CF (Correct Answer Options)"].fillna("").str.split("|")
    input_in_options = pd.Series([
        normalize(inp) in {normalize(t) for t in tok_list if t.strip()}
        for inp, tok_list in zip(trans_df["Input"].fillna(""), tokens)
    ], index=trans_df.index)

    trans_df["CF (Grader Disagrees)"] = input_in_options & trans_df["Outcome"].eq(0)
    trans_df["CF (Transaction ID)"] = "row-" + trans_df.index.astype(str)

    return trans_df


def describe(trans_df: pd.DataFrame) -> None:
    """Print the dataset counts the paper reports: transactions, students and classes, and the
    free-text transactions by whether they carry a response and how they were graded."""
    # The student id is course-scoped above; strip the course back off to count people.
    people = {s[len(c) + 2:] for s, c in zip(trans_df["Anon Student Id"], trans_df["Level (Course)"], strict=True)}
    print(f"{len(trans_df):,} transactions from {len(people):,} students "
          f"({trans_df['Anon Student Id'].nunique():,} student-course ids) "
          f"in {trans_df['Class'].nunique()} classes and {trans_df['Level (Course)'].nunique()} courses")

    free_text = trans_df[trans_df["CF (Question Type)"].isin(["Fill in Blank", "Short Answer"])]
    blank = free_text["Input"].eq("")
    timed_out = free_text["CF (Timed Out)"].str.upper().eq("TRUE")
    print(f"free text: {len(free_text):,} transactions, {blank.sum():,} blank "
          f"({(blank & timed_out).sum():,} timeouts), {(~blank).sum():,} non-blank, "
          f"{(~blank & free_text['Outcome'].eq(0)).sum():,} of them graded incorrect")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trans_path", type=Path, help="DataShop-style transaction export (tab-separated)")
    parser.add_argument("output_dir", type=Path, help="directory for questions/<Course>.jsonl and tx_prepared.txt")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    trans_df = prepare_transactions(args.trans_path)
    tx_path = args.output_dir / "tx_prepared.txt"
    trans_df.to_csv(tx_path, sep="\t", index=False)
    print(f"wrote {len(trans_df)} transactions to {tx_path} "
          f"({trans_df['CF (Grader Disagrees)'].sum()} grader disagreements flagged)")
    describe(trans_df)

    questions = extract_questions(trans_df)
    for q_type in questions:
        df = questions[q_type]
        print(f"{q_type}: {len(df)} questions, {(~df['has-mcq']).sum()} without an MCQ sibling.")

    q_dir = args.output_dir / "questions"
    q_dir.mkdir(parents=True, exist_ok=True)
    bank = pd.concat(questions.values(), ignore_index=True)
    bank["_order"] = bank["id"].str.split("-").str[1].astype(int)
    bank = bank.sort_values(["ds-course", "_order", "type"], kind="stable").drop(columns="_order")
    for course, df in bank.groupby("ds-course", sort=False):
        path = q_dir / f"{course.replace(' ', '-')}.jsonl"
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    print(f"wrote {bank['ds-course'].nunique()} question files to {q_dir}")

if __name__ == "__main__":
    main()
