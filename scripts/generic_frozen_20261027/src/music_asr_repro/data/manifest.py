from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import soundfile as sf


def write_jsonl(items: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audio_duration(path: str | Path) -> tuple[float, int]:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate), int(info.samplerate)


def build_librispeech_manifest(root: str | Path) -> list[dict[str, Any]]:
    """Build a manifest from a LibriSpeech split root such as `LibriSpeech/dev-clean`."""

    root = Path(root)
    items: list[dict[str, Any]] = []
    for transcript in sorted(root.rglob("*.trans.txt")):
        with transcript.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                utt_id, text = line.split(" ", 1)
                audio_path = transcript.parent / f"{utt_id}.flac"
                if not audio_path.exists():
                    continue
                duration, sr = audio_duration(audio_path)
                items.append(
                    {
                        "id": utt_id,
                        "audio": str(audio_path),
                        "text": text,
                        "duration": duration,
                        "sample_rate": sr,
                    }
                )
    return items


def build_music_manifest(root: str | Path) -> list[dict[str, Any]]:
    """Build a music/noise manifest from wav/flac files under root."""

    root = Path(root)
    paths = sorted(list(root.rglob("*.wav")) + list(root.rglob("*.flac")))
    items: list[dict[str, Any]] = []
    for idx, path in enumerate(paths):
        duration, sr = audio_duration(path)
        items.append(
            {
                "id": path.stem or f"music_{idx:06d}",
                "audio": str(path),
                "duration": duration,
                "sample_rate": sr,
            }
        )
    return items


def build_mixed_pairs(
    speech_items: list[dict[str, Any]],
    music_items: list[dict[str, Any]],
    snrs: list[float],
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Create deterministic speech/music/SNR pair metadata."""

    if not speech_items:
        raise ValueError("speech_items is empty")
    if not music_items:
        raise ValueError("music_items is empty")
    selected = speech_items if limit is None else speech_items[:limit]
    pairs: list[dict[str, Any]] = []
    for idx, speech in enumerate(selected):
        music = music_items[idx % len(music_items)]
        snr = snrs[idx % len(snrs)]
        pairs.append(
            {
                "id": f"{speech['id']}__{music['id']}__snr{snr:g}",
                "speech_audio": speech["audio"],
                "music_audio": music["audio"],
                "text": speech.get("text", ""),
                "snr_db": float(snr),
                "speech_duration": speech["duration"],
                "music_duration": music["duration"],
            }
        )
    return pairs

