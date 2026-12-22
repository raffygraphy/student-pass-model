"""Create the synthetic student dataset (train.csv and test.csv).

    python generate_data.py             # overwrites train.csv and test.csv
    python generate_data.py --preview   # only prints a summary, writes nothing

The students are made up, but the columns affect each other the way you would
expect in real life. Same seed = exactly the same students every time.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = Path(__file__).resolve().parent / "student_model" / "datasets"
SEED = 42
N_STUDENTS = 3000
TEST_SHARE = 0.2   # 20% goes to test.csv, which training never sees
PASS_MARK = 60     # final score needed to pass

# Share of blank values per column (real records are never complete)
BLANK_RATES = {
    "study_hours": 0.05,
    "sleep_hours": 0.08,
    "attendance_pct": 0.03,
    "previous_score": 0.06,
    "assignments_pct": 0.04,
    "screen_time_hours": 0.08,
    "extracurricular": 0.03,
    "part_time_job": 0.03,
    "internet_access": 0.02,
    "parent_education": 0.07,
    "gender": 0.02,
}


def make_students(n, rng):
    """Build n complete students, plus whether each one passed."""

    def yes_no(probability):
        return np.where(rng.random(n) < probability, "Yes", "No")

    # 1. HIDDEN traits. They shape everything below but are never saved,
    #    just like a real school can't measure them directly.
    ability = rng.normal(0, 1, n)
    motivation = rng.normal(0, 1, n)

    # 2. Background
    gender = rng.choice(["F", "M"], n)  # has NO effect on passing
    parent_education = rng.choice(
        ["High School", "College", "Postgraduate"], n, p=[0.50, 0.38, 0.12]
    )
    education_level = (
        pd.Series(parent_education)
        .map({"High School": 0, "College": 1, "Postgraduate": 2})
        .to_numpy()
    )
    internet_access = yes_no(0.78 + 0.09 * education_level)
    part_time_job = yes_no(0.30 - 0.08 * education_level)
    extracurricular = yes_no(np.clip(0.45 + 0.10 * motivation, 0.05, 0.95))
    has_job = part_time_job == "Yes"
    has_internet = internet_access == "Yes"

    # 3. Habits. A job costs study time and sleep; motivation helps.
    study_hours = np.clip(
        5.5 + 1.5 * motivation - 1.2 * has_job + rng.normal(0, 1.5, n), 0, 16
    )
    screen_time_hours = np.clip(
        4.0 - 0.6 * motivation + 0.5 * has_internet + rng.normal(0, 1.3, n), 0, 12
    )
    sleep_hours = np.clip(
        7.8 - 0.6 * has_job - 0.20 * screen_time_hours + rng.normal(0, 0.9, n), 3, 11
    )

    # 4. School records
    attendance_pct = np.clip(
        84 + 5 * motivation - 3 * has_job + rng.normal(0, 7, n), 30, 100
    )
    assignments_pct = np.clip(
        76 + 8 * motivation + 0.35 * (attendance_pct - 84) + rng.normal(0, 9, n), 0, 100
    )
    previous_score = np.clip(
        66 + 9 * ability + 4 * motivation + 2 * education_level + rng.normal(0, 6, n),
        0, 100,
    )

    # 5. Final score. The last line is luck: exam nerves, illness, a good guess.
    #    It is why no model can reach 100%.
    final_score = (
        65
        + 0.45 * (previous_score - 67)
        + 1.3 * (study_hours - 5)
        + 0.25 * (attendance_pct - 83)
        + 0.18 * (assignments_pct - 76)
        - 1.2 * (sleep_hours - 7.5) ** 2   # too little OR too much sleep hurts
        + 1.5 * has_internet
        + 1.0 * (extracurricular == "Yes")
        + rng.normal(0, 6, n)
    )

    return pd.DataFrame({
        "study_hours": study_hours.round(1),
        "sleep_hours": sleep_hours.round(1),
        "attendance_pct": attendance_pct.round(1),
        "previous_score": previous_score.round(0),
        "assignments_pct": assignments_pct.round(0),
        "screen_time_hours": screen_time_hours.round(1),
        "extracurricular": extracurricular,
        "part_time_job": part_time_job,
        "internet_access": internet_access,
        "parent_education": parent_education,
        "gender": gender,
        # final_score itself is NOT saved: it would give the answer away (leakage)
        "passed": (final_score >= PASS_MARK).astype(int),
    })


def add_blanks(students, rng):
    """Remove some values at random, to practice handling missing data."""
    students = students.copy()
    for column, rate in BLANK_RATES.items():
        students.loc[rng.random(len(students)) < rate, column] = np.nan
    return students


def print_summary(train, test):
    print(f"train: {len(train)} students, {train['passed'].mean():.1%} passed")
    print(f"test:  {len(test)} students, {test['passed'].mean():.1%} passed")
    print("\nNumeric columns (train):")
    numbers = train.drop(columns="passed").describe().loc[["mean", "min", "max"]]
    print(numbers.T.round(1).to_string())
    print("\nPass rate by group (train):")
    for column in ["part_time_job", "parent_education", "gender"]:
        rates = train.groupby(column)["passed"].mean()
        print(f"  {column}: " + ", ".join(f"{k} {v:.0%}" for k, v in rates.items()))
    blanks = train.isna().sum().sum() / train.drop(columns="passed").size
    print(f"\nBlank values: {blanks:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true",
                        help="print the summary without writing any file")
    args = parser.parse_args()

    # One random generator, started from a fixed seed, makes every choice
    rng = np.random.default_rng(SEED)
    students = add_blanks(make_students(N_STUDENTS, rng), rng)

    # Every row is independent, so the first 20% is already a random sample
    n_test = int(N_STUDENTS * TEST_SHARE)
    test, train = students.iloc[:n_test], students.iloc[n_test:]
    print_summary(train, test)

    if args.preview:
        print("\nPreview only, no files written.")
        return
    train.to_csv(DATASETS / "train.csv", index=False)
    test.to_csv(DATASETS / "test.csv", index=False)
    print(f"\nSaved train.csv and test.csv in {DATASETS}")


if __name__ == "__main__":
    main()
