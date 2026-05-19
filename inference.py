'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from config import P2MConfig, add_config_arguments, config_from_args
from dataloader import DialogueExample, collate_dialogue_batch, normalize_speaker_name
from train import P2MLightningModule, build_datamodule_and_cache


def select_device(config: P2MConfig) -> torch.device:
    'English documentation.'
    if config.accelerator == "cpu":
        return torch.device("cpu")
    if config.accelerator in {"gpu", "cuda", "auto"} and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_inference_example(items: List[Dict], config, tokenizer, speaker2id: Dict[str, int]) -> DialogueExample:
    'English documentation.'
    token_ids: List[int] = []
    cls_positions: List[int] = []
    speaker_ids: List[int] = []
    raw_utterances: List[Dict] = []
    unknown_id = speaker2id[config.unknown_speaker]

    for item in items:
        text = str(item.get("text", "")).strip()
        remaining = config.max_len - len(token_ids)
        if remaining <= 2:
            break
        tokens = tokenizer.tokenize(text)
        if len(tokens) + 2 > remaining:
            tokens = tokens[: remaining - 2]
        cls_positions.append(len(token_ids))
        token_ids.append(tokenizer.cls_token_id)
        token_ids.extend(tokenizer.convert_tokens_to_ids(tokens))
        token_ids.append(tokenizer.sep_token_id)
        speaker = normalize_speaker_name(item.get("speaker", config.unknown_speaker), config.unknown_speaker)
        speaker_ids.append(speaker2id.get(speaker, unknown_id))
        raw_utterances.append({"speaker": speaker, "text": text})

    if not cls_positions:
        raise ValueError('English documentation.')

    dummy = torch.zeros(len(cls_positions), dtype=torch.long)
    return DialogueExample(
        conv_id="inference",
        token_ids=torch.tensor(token_ids, dtype=torch.long),
        clause_cls_indices=torch.tensor(cls_positions, dtype=torch.long),
        emotions=dummy.clone(),
        sentiments=dummy.clone(),
        speaker_ids=torch.tensor(speaker_ids, dtype=torch.long),
        raw_utterances=raw_utterances,
        sample_weight=1.0,
    )


def load_input_dialogue(args: argparse.Namespace) -> List[Dict]:
    'English documentation.'
    if args.input_json:
        data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "conversation" in data:
            return data["conversation"]
        if isinstance(data, list):
            return data
        raise ValueError('English documentation.')
    if not args.text:
        raise ValueError('English documentation.')
    return [{"speaker": args.speaker, "text": args.text}]


@torch.no_grad()
def run_inference(args: argparse.Namespace) -> Dict:
    'English documentation.'
    config = config_from_args(args)
    datamodule, cache = build_datamodule_and_cache(config)
    model = P2MLightningModule.load_from_checkpoint(
        args.checkpoint,
        config=config,
        tokenizer_len=len(datamodule.tokenizer),
        num_speakers=datamodule.num_speakers,
        persona_cache=cache,
    )
    model.eval()
    device = select_device(config)
    model.to(device)

    items = load_input_dialogue(args)
    example = build_inference_example(items, config, datamodule.tokenizer, datamodule.speaker2id)
    batch = collate_dialogue_batch([example], datamodule.tokenizer)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    output = model(batch, return_aux=False)
    probs = torch.softmax(output.emotion_logits[0, : len(example.speaker_ids)], dim=-1).detach().cpu()
    pred_ids = torch.argmax(probs, dim=-1).tolist()

    predictions = []
    for item, pred_id, prob in zip(example.raw_utterances, pred_ids, probs.tolist()):
        predictions.append(
            {
                "speaker": item["speaker"],
                "text": item["text"],
                "emotion": config.emotion_labels[pred_id],
                "probabilities": {label: float(value) for label, value in zip(config.emotion_labels, prob)},
            }
        )
    return {"predictions": predictions}


def parse_args() -> argparse.Namespace:
    'English documentation.'
    parser = argparse.ArgumentParser(description='English documentation.')
    parser.add_argument("--checkpoint", type=str, required=True, help='English documentation.')
    parser.add_argument("--text", type=str, default="", help='English documentation.')
    parser.add_argument("--speaker", type=str, default="other", help='English documentation.')
    parser.add_argument("--input_json", type=str, default="", help='English documentation.')
    parser.add_argument("--output_json", type=str, default="", help='English documentation.')
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    'English documentation.'
    args = parse_args()
    result = run_inference(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
