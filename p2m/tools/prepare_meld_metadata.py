from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


SPLITS = {
    "train": "train_sent_emo.csv",
    "valid": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}


def clean_text(value: str) -> str:
    translations = str.maketrans(
        {
            "\x91": "'",
            "\x92": "'",
            "\x93": '"',
            "\x94": '"',
            "\x96": "-",
            "\x97": "-",
        }
    )
    return " ".join(value.translate(translations).strip().lower().split())


def build_conversations(csv_path: Path) -> list[dict]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Utterance",
            "Speaker",
            "Emotion",
            "Dialogue_ID",
            "Utterance_ID",
            "Season",
            "Episode",
            "StartTime",
            "EndTime",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            dialogue_id = int(row["Dialogue_ID"])
            utterance_id = int(row["Utterance_ID"])
            grouped[dialogue_id].append(
                {
                    "emotion": clean_text(row["Emotion"]),
                    "speaker": clean_text(row["Speaker"]),
                    "text": clean_text(row["Utterance"]),
                    "utterance_ID": utterance_id,
                    "video_name": f"dia{dialogue_id}utt{utterance_id}.mp4",
                    "video_source": [
                        f"S{int(row['Season']):02d}E{int(row['Episode']):02d}",
                        row["StartTime"].replace(",", "."),
                        row["EndTime"].replace(",", "."),
                    ],
                }
            )
    conversations = []
    for dialogue_id in sorted(grouped):
        utterances = sorted(grouped[dialogue_id], key=lambda item: item["utterance_ID"])
        ids = [item["utterance_ID"] for item in utterances]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate utterance ID in dialogue {dialogue_id}")
        conversations.append(
            {"conversation": utterances, "conversation_ID": dialogue_id}
        )
    return conversations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the conversation JSON metadata used by P2M from MELD CSV files."
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/MELD"))
    parser.add_argument("--output-root", type=Path, default=Path("data/meld"))
    args = parser.parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, filename in SPLITS.items():
        conversations = build_conversations(raw_root / filename)
        output_path = output_root / f"{split}.json"
        output_path.write_text(
            json.dumps(conversations, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary[split] = {
            "conversations": len(conversations),
            "utterances": sum(len(item["conversation"]) for item in conversations),
            "output": str(output_path),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
