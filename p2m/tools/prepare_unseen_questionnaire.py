from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from p2m.data.persona_questionnaire import MINI_IPIP_ITEMS


HUMAN_SPEAKERS = (
    "mrs. bing",
    "brenda",
    "the teacher",
    "the stripper",
    "tommy",
    "mr. kaplan",
    "doctor connelly",
)
NON_PERSON_SPEAKER = "hypnosis tape"
SELECTED_CONVERSATIONS = (39, 111, 128, 167, 168, 224, 234, 247, 249, 268)
EXPECTED_TARGET_COUNTS = {
    "hypnosis tape": 9,
    "mrs. bing": 9,
    "mr. kaplan": 8,
    "the stripper": 8,
    "tommy": 8,
    "the teacher": 7,
    "brenda": 5,
    "doctor connelly": 5,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_speaker(value: str) -> str:
    return " ".join(value.strip().lower().split())


def ffprobe_duration(path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(completed.stdout.strip())


def write_forms(output_dir: Path) -> list[Path]:
    forms_dir = output_dir / "forms"
    forms_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(1, 4):
        rater_id = f"rater_{index:02d}"
        path = forms_dir / f"{rater_id}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "rater_id",
                    "dataset",
                    "speaker",
                    "item_id",
                    "observer_statement",
                    "response_1_to_5",
                    "evidence_note_optional",
                )
            )
            for speaker in HUMAN_SPEAKERS:
                for item in MINI_IPIP_ITEMS:
                    writer.writerow(
                        (rater_id, "meld", speaker, item.item_id, item.text, "", "")
                    )
        paths.append(path)
    return paths


def write_transcript(
    output_path: Path,
    conversation_id: int,
    utterances: list[dict],
    selected_speakers: set[str],
) -> None:
    target_speakers = sorted(
        {
            normalize_speaker(item["speaker"])
            for item in utterances
            if normalize_speaker(item["speaker"]) in selected_speakers
        }
    )
    lines = [
        f"# MELD test conversation {conversation_id}",
        "",
        f"目标标签：{', '.join(target_speakers)}",
        "",
        "> 本文件只提供说话人、顺序和文本，不包含情绪标签、模型预测或人格分数。",
        "",
    ]
    for item in utterances:
        speaker = normalize_speaker(item["speaker"])
        marker = "【目标人物】" if speaker in selected_speakers else ""
        lines.append(
            f"- `{int(item['utterance_ID']):02d}` **{speaker}** {marker}: {item['text']}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def concatenate_video(source_paths: list[Path], destination: Path) -> None:
    inputs = [argument for path in source_paths for argument in ("-i", str(path))]
    filters = []
    concat_inputs = []
    for index in range(len(source_paths)):
        filters.append(
            f"[{index}:v:0]scale=1280:720:force_original_aspect_ratio=decrease,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=25,"
            f"format=yuv420p,setpts=PTS-STARTPTS[v{index}]"
        )
        filters.append(
            f"[{index}:a:0]aresample=48000,aformat=sample_fmts=fltp:"
            f"sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{index}]"
        )
        concat_inputs.append(f"[v{index}][a{index}]")
    filters.append(
        "".join(concat_inputs)
        + f"concat=n={len(source_paths)}:v=1:a=1[outv][outa]"
    )
    completed = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"ffmpeg failed for {destination}: {completed.stderr[-4000:]}"
        )


def prepare_evidence(
    meld_json: Path,
    video_root: Path,
    output_dir: Path,
    skip_videos: bool,
) -> dict:
    conversations = json.loads(meld_json.read_text(encoding="utf-8"))
    by_id = {int(value["conversation_ID"]): value["conversation"] for value in conversations}
    if any(value not in by_id for value in SELECTED_CONVERSATIONS):
        missing = sorted(set(SELECTED_CONVERSATIONS) - set(by_id))
        raise ValueError(f"Missing selected MELD conversations: {missing}")

    evidence_dir = output_dir / "evidence"
    transcript_dir = evidence_dir / "transcripts"
    video_dir = evidence_dir / "videos"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    if not skip_videos:
        video_dir.mkdir(parents=True, exist_ok=True)

    selected_speakers = set(HUMAN_SPEAKERS) | {NON_PERSON_SPEAKER}
    observed_counts: Counter[str] = Counter()
    conversation_records = []
    utterance_records = []
    speaker_conversations: dict[str, list[int]] = defaultdict(list)

    for conversation_id in SELECTED_CONVERSATIONS:
        utterances = sorted(by_id[conversation_id], key=lambda value: int(value["utterance_ID"]))
        targets = sorted(
            {
                normalize_speaker(value["speaker"])
                for value in utterances
                if normalize_speaker(value["speaker"]) in selected_speakers
            }
        )
        if not targets:
            raise ValueError(f"Conversation {conversation_id} has no selected speaker")
        for speaker in targets:
            speaker_conversations[speaker].append(conversation_id)

        transcript_path = transcript_dir / f"test_dia{conversation_id:03d}.md"
        write_transcript(transcript_path, conversation_id, utterances, selected_speakers)

        source_paths = []
        source_duration = 0.0
        for item in utterances:
            utterance_id = int(item["utterance_ID"])
            speaker = normalize_speaker(item["speaker"])
            source = video_root / f"dia{conversation_id}_utt{utterance_id}.mp4"
            if not source.is_file():
                raise FileNotFoundError(source)
            duration = ffprobe_duration(source)
            source_duration += duration
            source_paths.append(source)
            if speaker in selected_speakers:
                observed_counts[speaker] += 1
            utterance_records.append(
                {
                    "sample_id": f"test:{conversation_id}:{utterance_id}",
                    "conversation_id": conversation_id,
                    "utterance_id": utterance_id,
                    "speaker": speaker,
                    "is_selected_target": speaker in selected_speakers,
                    "is_human_questionnaire_target": speaker in HUMAN_SPEAKERS,
                    "text": item["text"],
                    "source_video": str(source.resolve()),
                    "source_duration_seconds": duration,
                    "source_sha256": sha256(source),
                }
            )

        video_path = video_dir / f"test_dia{conversation_id:03d}.mp4"
        if not skip_videos:
            concatenate_video(source_paths, video_path)
            video_duration = ffprobe_duration(video_path)
            video_hash = sha256(video_path)
        else:
            video_duration = None
            video_hash = None
        conversation_records.append(
            {
                "conversation_id": conversation_id,
                "target_speakers": targets,
                "num_utterances": len(utterances),
                "source_duration_seconds": source_duration,
                "transcript": str(transcript_path.relative_to(output_dir)),
                "transcript_sha256": sha256(transcript_path),
                "video": str(video_path.relative_to(output_dir)) if not skip_videos else None,
                "video_duration_seconds": video_duration,
                "video_sha256": video_hash,
            }
        )

    if dict(observed_counts) != EXPECTED_TARGET_COUNTS:
        raise ValueError(
            f"Selected-speaker counts changed: expected={EXPECTED_TARGET_COUNTS}, "
            f"observed={dict(observed_counts)}"
        )
    if sum(observed_counts.values()) != 59 or len(utterance_records) != 124:
        raise ValueError("Frozen cohort must contain 59 target and 124 conversation utterances")

    manifest = {
        "schema_version": 1,
        "dataset": "MELD",
        "split": "test",
        "questionnaire_speakers": list(HUMAN_SPEAKERS),
        "non_person_fallback": {
            "speaker": NON_PERSON_SPEAKER,
            "policy": "excluded from B5 questionnaire; retains Other prior",
        },
        "selected_target_counts": dict(observed_counts),
        "speaker_conversations": dict(speaker_conversations),
        "conversations": conversation_records,
        "utterances": utterance_records,
    }
    manifest_path = evidence_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def write_readme(output_dir: Path, forms: list[Path], manifest: dict) -> None:
    rows = []
    for speaker in HUMAN_SPEAKERS:
        conversations = manifest["speaker_conversations"][speaker]
        rows.append(
            f"| {speaker} | {EXPECTED_TARGET_COUNTS[speaker]} | "
            + ", ".join(f"test:{value}" for value in conversations)
            + " |"
        )
    content = [
        "# MELD unseen-speaker Observer B5 标注包",
        "",
        "本目录是在模型评估前冻结的人格问卷材料。三位专家各自填写 `forms/` 中与本人编号对应的一份 CSV；其他材料只读。",
        "",
        "## 交付内容",
        "",
        "- `ANNOTATION_GUIDE_ZH.md`：正式中文标注指南；",
        "- `forms/rater_01.csv` 至 `rater_03.csv`：三份独立问卷，每份 7 人 × 20 题 = 140 行；",
        "- `evidence/videos/`：按话语顺序合并的 conversation 视频；",
        "- `evidence/transcripts/`：不含情绪标签的逐话语文本；",
        "- `evidence/manifest.json`：样本、来源和文件哈希审计记录。",
        "",
        "## 人物与证据范围",
        "",
        "| speaker | 目标话语数 | conversation |",
        "|---|---:|---|",
        *rows,
        "",
        "`hypnosis tape` 的 9 条话语仍属于后续 59 条评估队列，但它是录音而非人物，因此不填写 B5；Observer 条件下继续使用 Other prior。其 conversation `test:224` 仅保留在队列审计材料中。",
        "",
        "## 提交",
        "",
        "专家只返还本人填写完成的 CSV。请不要重命名文件，也不要修改表头、固定列、行数或行序。",
        "",
        "## 冻结信息",
        "",
        f"- 问卷文件数：{len(forms)}",
        "- 每份问卷数据行：140",
        "- 目标人物：7",
        "- 后续评估目标话语：59（含 9 条 hypnosis tape）",
        "- 选中 conversation：10，共 124 条上下文话语",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(content), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the frozen MELD unseen-speaker observer questionnaire bundle."
    )
    parser.add_argument("--meld-json", default="data/meld/test.json")
    parser.add_argument("--video-root", default="data/MELD/test")
    parser.add_argument(
        "--output-dir", default="experiments/unseen_speaker/questionnaire"
    )
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Create forms, transcripts, and manifest without concatenated videos.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    forms = write_forms(output_dir)
    manifest = prepare_evidence(
        Path(args.meld_json).expanduser().resolve(),
        Path(args.video_root).expanduser().resolve(),
        output_dir,
        args.skip_videos,
    )
    write_readme(output_dir, forms, manifest)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "forms": [str(value) for value in forms],
                "questionnaire_rows_per_form": len(HUMAN_SPEAKERS)
                * len(MINI_IPIP_ITEMS),
                "target_utterances": sum(EXPECTED_TARGET_COUNTS.values()),
                "context_utterances": len(manifest["utterances"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
