#!/usr/bin/env python3
"""
Create an answer template JSONL from the raw samples file.
If `answer`, `aliases`, or `answer_status` are missing, they are added but left empty/unknown.
This script does NOT attempt to guess answers.
"""
import json
from pathlib import Path
import argparse


def prepare(input_path: Path, output_path: Path):
    out_lines = []
    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "answer" not in obj:
                obj["answer"] = ""
            if "aliases" not in obj:
                obj["aliases"] = []
            if "answer_status" not in obj:
                obj["answer_status"] = "unknown"
            out_lines.append(json.dumps(obj, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for l in out_lines:
            fout.write(l + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/samples_pilot_40.jsonl")
    p.add_argument("--output", default="data/samples_pilot_40_answer_template.jsonl")
    args = p.parse_args()
    prepare(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
