"""Command-line interface for audio metadata and analysis extraction."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Iterable

import numpy as np
import pandas as pd
import importlib
import importlib.util


AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".aiff",
    ".aif",
    ".alac",
    ".wma",
    ".caf",
}


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract audio metadata and analysis to CSV/XLSX."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing audio files")
    parser.add_argument(
        "output_path",
        type=Path,
        help="Output path (.csv or .xlsx)",
    )
    return parser.parse_args()


def list_audio_files(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")
    return sorted(
        [path for path in root.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS]
    )


def run_ffprobe(file_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe not found. Install ffmpeg and ensure it is on PATH.") from exc
    return json.loads(result.stdout)


def extract_ffprobe_metadata(file_path: Path) -> dict[str, Any]:
    probe = run_ffprobe(file_path)
    streams = probe.get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_stream = audio_streams[0] if audio_streams else {}
    fmt = probe.get("format", {})

    duration_s = fmt.get("duration")
    duration_ms = None
    if duration_s is not None:
        try:
            duration_ms = int(float(duration_s) * 1000)
        except ValueError:
            duration_ms = None

    bit_depth = (
        audio_stream.get("bits_per_sample")
        or audio_stream.get("bits_per_raw_sample")
    )

    bitrate = audio_stream.get("bit_rate") or fmt.get("bit_rate")
    if bitrate is not None:
        try:
            bitrate = int(bitrate)
        except ValueError:
            bitrate = None

    bit_rate_mode = (
        audio_stream.get("bit_rate_mode")
        or audio_stream.get("tags", {}).get("bit_rate_mode")
    )
    if bit_rate_mode:
        bit_rate_mode = bit_rate_mode.lower()
    vbr_cbr = None
    if bit_rate_mode:
        if "vbr" in bit_rate_mode:
            vbr_cbr = "VBR"
        elif "cbr" in bit_rate_mode:
            vbr_cbr = "CBR"

    file_size = fmt.get("size")
    if file_size is None:
        file_size = file_path.stat().st_size
    else:
        try:
            file_size = int(file_size)
        except ValueError:
            file_size = file_path.stat().st_size

    return {
        "filename": file_path.name,
        "filepath": str(file_path),
        "container": fmt.get("format_name"),
        "codec": audio_stream.get("codec_name"),
        "sample_rate": _to_int(audio_stream.get("sample_rate")),
        "bit_depth": _to_int(bit_depth),
        "bitrate": bitrate,
        "bitrate_mode": vbr_cbr,
        "duration_ms": duration_ms,
        "file_size": file_size,
    }


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_imports() -> dict[str, Any]:
    modules: dict[str, Any] = {}
    if importlib.util.find_spec("librosa") is not None:
        modules["librosa"] = importlib.import_module("librosa")
    else:
        LOGGER.warning("librosa not installed; skipping analysis features")

    if importlib.util.find_spec("madmom") is not None:
        modules["madmom"] = importlib.import_module("madmom")
    else:
        LOGGER.warning("madmom not installed; skipping analysis features")

    if importlib.util.find_spec("essentia.standard") is not None:
        modules["essentia"] = importlib.import_module("essentia.standard")
    else:
        LOGGER.warning("essentia not installed; skipping analysis features")

    if importlib.util.find_spec("pyloudnorm") is not None:
        modules["pyloudnorm"] = importlib.import_module("pyloudnorm")
    else:
        LOGGER.warning("pyloudnorm not installed; skipping analysis features")

    return modules


def analyze_audio(file_path: Path, modules: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    librosa = modules.get("librosa")
    if not librosa:
        return results

    y, sr = librosa.load(str(file_path), sr=None, mono=True)

    results.update(_librosa_features(y, sr, librosa))

    madmom = modules.get("madmom")
    if madmom:
        results.update(_madmom_features(file_path, madmom))

    essentia = modules.get("essentia")
    if essentia:
        results.update(_essentia_features(y, sr, essentia))

    pyln = modules.get("pyloudnorm")
    if pyln:
        results.update(_loudness_features(y, sr, pyln))

    results.update(_fpcalc_features(file_path))

    return results


def _librosa_features(y: np.ndarray, sr: int, librosa: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)

    results["tempo_bpm"] = float(tempo) if tempo is not None else None
    results["beat_timestamps"] = _json_list(beat_times)
    results["onset_rate_per_sec"] = (
        float(len(onset_times) / (len(y) / sr)) if len(y) > 0 else None
    )

    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    spectral_flatness = librosa.feature.spectral_flatness(y=y).mean()

    results.update(
        {
            "spectral_centroid": float(spectral_centroid),
            "spectral_rolloff": float(spectral_rolloff),
            "spectral_bandwidth": float(spectral_bandwidth),
            "spectral_flatness": float(spectral_flatness),
        }
    )

    rms = librosa.feature.rms(y=y).mean()
    results["rms_level"] = float(rms)
    results["peak_amplitude"] = float(np.max(np.abs(y))) if len(y) else None

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    results["chroma_summary"] = _json_list(chroma.mean(axis=1))
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
    results["tonal_centroid"] = _json_list(tonnetz.mean(axis=1))
    results["key_changes"] = json.dumps(_estimate_key_changes(y, sr, librosa))

    energy_curve = librosa.feature.rms(y=y)[0]
    results["energy_curve"] = _json_list(energy_curve)

    boundaries = _segment_boundaries(y, sr, librosa)
    results["section_boundaries"] = _json_list(boundaries)

    return results


def _segment_boundaries(y: np.ndarray, sr: int, librosa: Any) -> list[float]:
    if len(y) == 0:
        return []
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    recurrence = librosa.segment.recurrence_matrix(mfcc, mode="affinity", sym=True)
    segments = librosa.segment.agglomerative(recurrence, 8)
    boundaries = librosa.segment.boundaries(segments)
    times = librosa.frames_to_time(boundaries, sr=sr)
    return [float(t) for t in times]


def _estimate_key_changes(
    y: np.ndarray, sr: int, librosa: Any, window_s: int = 10
) -> list[dict[str, Any]]:
    if len(y) == 0:
        return []
    window_samples = int(sr * window_s)
    if window_samples <= 0:
        return []
    key_changes: list[dict[str, Any]] = []
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for start in range(0, len(y), window_samples):
        end = min(start + window_samples, len(y))
        chroma = librosa.feature.chroma_cqt(y=y[start:end], sr=sr)
        if chroma.size == 0:
            continue
        pitch_class = int(np.argmax(chroma.mean(axis=1)))
        key_changes.append({"time": start / sr, "key": note_names[pitch_class]})
    return key_changes


def _madmom_features(file_path: Path, madmom: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    try:
        tempo_proc = madmom.features.tempo.TempoEstimationProcessor(fps=100)
        act_proc = madmom.features.beats.RNNBeatProcessor()
        activations = act_proc(str(file_path))
        tempos = tempo_proc(activations)
        if tempos is not None and len(tempos) > 0:
            results["tempo_range"] = _json_list(tempos[:, 0])
            results["tempo_confidence"] = float(np.max(tempos[:, 1]))
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("madmom tempo extraction failed: %s", exc)

    try:
        downbeat_proc = madmom.features.downbeats.RNNDownBeatProcessor()
        dbn_proc = madmom.features.downbeats.DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4])
        downbeats = dbn_proc(downbeat_proc(str(file_path)))
        results["downbeat_timestamps"] = _json_list(downbeats[:, 0])
        time_signature = _estimate_time_signature(downbeats)
        results["time_signature"] = time_signature
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("madmom downbeat extraction failed: %s", exc)

    return results


def _estimate_time_signature(downbeats: np.ndarray) -> str | None:
    if downbeats is None or len(downbeats) < 2:
        return None
    beats_per_bar = []
    current = 1
    for idx in range(1, len(downbeats)):
        if downbeats[idx][1] == 1:
            beats_per_bar.append(current)
            current = 1
        else:
            current += 1
    if not beats_per_bar:
        return None
    estimated = int(np.median(beats_per_bar))
    return f"{estimated}/4"


def _essentia_features(y: np.ndarray, sr: int, essentia: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    try:
        key_extractor = essentia.KeyExtractor(profileType="temperley")
        key, scale, strength = key_extractor(y)
        results["key"] = key
        results["mode"] = scale
        results["key_confidence"] = float(strength)
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("essentia key extraction failed: %s", exc)

    try:
        vad = essentia.VoiceActivityDetector()
        speech_prob = vad(y)
        results["speech_probability"] = float(np.mean(speech_prob))
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("essentia voice activity failed: %s", exc)

    return results


def _loudness_features(y: np.ndarray, sr: int, pyln: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    try:
        meter = pyln.Meter(sr)
        results["lufs_integrated"] = float(meter.integrated_loudness(y))
        results["loudness_range"] = float(meter.loudness_range(y))
        results["true_peak"] = float(pyln.true_peak(y))
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("pyloudnorm loudness extraction failed: %s", exc)
    return results


def _fpcalc_features(file_path: Path) -> dict[str, Any]:
    cmd = ["fpcalc", "-json", str(file_path)]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        LOGGER.warning("fpcalc not found; skipping fingerprint")
        return {}
    except subprocess.CalledProcessError as exc:
        LOGGER.warning("fpcalc failed: %s", exc)
        return {}

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}
    return {
        "fingerprint": data.get("fingerprint"),
        "fingerprint_duration": data.get("duration"),
    }


def _json_list(values: Iterable[Any]) -> str:
    return json.dumps([_to_float(value) for value in values])


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_rows(file_paths: list[Path]) -> list[dict[str, Any]]:
    modules = _safe_imports()
    rows = []
    for file_path in file_paths:
        metadata = extract_ffprobe_metadata(file_path)
        analysis = analyze_audio(file_path, modules)
        rows.append({**metadata, **analysis})
    return rows


def write_output(rows: list[dict[str, Any]], output_path: Path) -> None:
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False)
    elif output_path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(output_path, index=False)
    else:
        raise ValueError("Output path must end with .csv or .xlsx")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    files = list_audio_files(args.input_dir)
    if not files:
        LOGGER.warning("No audio files found in %s", args.input_dir)
    rows = build_rows(files)
    write_output(rows, args.output_path)
    LOGGER.info("Wrote %s rows to %s", len(rows), args.output_path)


if __name__ == "__main__":
    main()
