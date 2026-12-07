"""Rebuild the SHARLOCK pilot from the original CheXpert Plus Findings labels."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "dataset/findings_fixed.json"
OUTPUT = PROJECT_ROOT / "data/processed/chexpert_plus_pilot_manifest.csv"
FINDINGS = ("Pleural Effusion", "Cardiomegaly", "Consolidation")
FIELDS = ("patient_id", "study_id", "path_to_image", "finding", "raw_label", "split")
PER_GROUP = 100
SEED = 42


def select_rows(source):
    studies = defaultdict(dict)
    with source.open(encoding="utf-8") as records:
        for line in records:
            record = json.loads(line)
            path = record["path_to_image"]
            split, patient, study, _ = path.split("/")
            if split != "train":
                continue
            labels = tuple(record[finding] for finding in FINDINGS)
            images = studies[patient, study]
            if path in images and images[path] != labels:
                raise ValueError(f"Inconsistent source records for image {path}")
            images[path] = labels

    groups = defaultdict(list)
    for images in studies.values():
        # Count all distinct images in the study before filtering on view or label.
        if len(images) != 1:
            continue
        path, labels = next(iter(images.items()))
        if path.endswith("_frontal.jpg"):
            for finding, label in zip(FINDINGS, labels):
                if label in (1.0, 0.0):
                    groups[finding, label].append(path)

    selected = []
    for finding in FINDINGS:
        for label in (1.0, 0.0):
            candidates = pd.Series(sorted(groups[finding, label]), dtype=str)
            for path in candidates.sample(n=PER_GROUP, replace=False, random_state=SEED):
                split, patient, study, _ = path.split("/")
                selected.append((patient, study, path, finding, label, split))
    return selected


def write_manifest(source, output):
    rows = select_rows(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)
        temporary.replace(output)


if __name__ == "__main__":
    write_manifest(SOURCE, OUTPUT)
