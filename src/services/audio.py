import platform
import shutil
import subprocess
import wave
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from mlx_audio.tts.utils import load_model


def save_wav(audio: np.ndarray, sample_rate: int, out_path: Path) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def play_audio(path: Path) -> bool:
    system = platform.system()
    if system == "Darwin" and shutil.which("afplay"):
        subprocess.run(["afplay", str(path)], check=False)
        return True
    if system == "Linux" and shutil.which("aplay"):
        subprocess.run(["aplay", str(path)], check=False)
        return True
    if system == "Windows":
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(New-Object Media.SoundPlayer '{path}').PlaySync()",
            ],
            check=False,
        )
        return True

    print(f"Saved audio to {path}, but no supported player was found on this OS.")
    return False


def _default_output_path() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return Path(f"generated-{timestamp}.wav")


def play_saved_audio(path: str | Path) -> str:
    """Play a previously generated audio file."""
    audio_path = Path(path).expanduser().resolve()
    if not audio_path.exists():
        return json.dumps(
            {
                "ok": False,
                "path": str(audio_path),
                "played": False,
                "error": "audio file not found",
            }
        )

    was_played = play_audio(audio_path)
    if was_played:
        return json.dumps(
            {
                "ok": True,
                "path": str(audio_path),
                "played": True,
            }
        )
    return json.dumps(
        {
            "ok": False,
            "path": str(audio_path),
            "played": False,
            "error": "audio file is available but could not be auto-played",
        }
    )


def generate_audio(
    text: str,
    voice: str = "af_heart",
    out_path: Path | None = None,
    auto_play: bool = True,
) -> str:
    """
    Generate speech audio from text and save it as a WAV file.
    Returns a summary string with the file path and playback status.
    """
    audio_path = (out_path or _default_output_path()).expanduser().resolve()
    model = load_model("mlx-community/Kokoro-82M-bf16")
    for result in model.generate(text, voice=voice):
        audio_np = np.array(result.audio, copy=False)
        save_wav(audio_np, result.sample_rate, audio_path)
        was_played = auto_play and play_audio(audio_path)
        return json.dumps(
            {
                "ok": True,
                "path": str(audio_path),
                "sample_rate": result.sample_rate,
                "sample_count": int(audio_np.shape[0]),
                "auto_play_requested": auto_play,
                "auto_played": was_played,
            }
        )
    return json.dumps(
        {
            "ok": False,
            "path": None,
            "auto_play_requested": auto_play,
            "auto_played": False,
            "error": "audio generation produced no output",
        }
    )


if __name__ == "__main__":
    generate_audio("Hello world it thanks for coming")
