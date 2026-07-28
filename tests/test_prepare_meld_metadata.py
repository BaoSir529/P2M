import csv

from p2m.tools.prepare_meld_metadata import build_conversations, clean_text


def test_clean_text_normalizes_meld_smart_punctuation():
    assert clean_text("  Chandler\x92s   JOB  ") == "chandler's job"


def test_build_conversations_groups_and_orders_rows(tmp_path):
    path = tmp_path / "train_sent_emo.csv"
    fields = [
        "Utterance",
        "Speaker",
        "Emotion",
        "Dialogue_ID",
        "Utterance_ID",
        "Season",
        "Episode",
        "StartTime",
        "EndTime",
    ]
    rows = [
        ["Second", "Ross", "anger", "2", "1", "3", "4", "00:00:02,000", "00:00:03,000"],
        ["First", "Rachel", "neutral", "2", "0", "3", "4", "00:00:00,000", "00:00:01,000"],
        ["Other", "Joey", "joy", "1", "0", "1", "2", "00:00:00,000", "00:00:01,000"],
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)
    result = build_conversations(path)
    assert [item["conversation_ID"] for item in result] == [1, 2]
    assert [item["utterance_ID"] for item in result[1]["conversation"]] == [0, 1]
    assert result[1]["conversation"][0]["video_name"] == "dia2utt0.mp4"
    assert result[1]["conversation"][0]["video_source"] == [
        "S03E04",
        "00:00:00.000",
        "00:00:01.000",
    ]
