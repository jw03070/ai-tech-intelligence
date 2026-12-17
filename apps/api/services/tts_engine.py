"""Natural $0 Korean Neural TTS Studio: Supertone Supertonic 3 (Local ONNX) + Microsoft 2nd-Gen MultilingualNeural.

Solves robotic speech by:
1. Running Supertone Supertonic 3 (Korea's top studio-grade local ONNX TTS, 100% offline & $0) as primary engine.
2. Providing Microsoft 2nd-Gen MultilingualNeural voices (Hyunsu, Ava, Andrew) as zero-cost cloud alternatives.
3. Supporting on-demand synthesis + disk caching under gitignored `data/audio/` for BOTH Daily Briefings and all 84 Study lessons.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import edge_tts

from apps.api.config import Settings, get_settings
from apps.api.services.insight_service import clean_text_for_speech


@dataclass(frozen=True)
class VoicePreset:
    id: str
    label_ko: str
    engine: str  # "supertonic" | "edge_tts"
    voice_key: str  # e.g. "F1", "M1", "ko-KR-HyunsuMultilingualNeural"
    gender: str
    style_ko: str
    recommended: bool = False


VOICE_PRESETS: tuple[VoicePreset, ...] = (
    VoicePreset(
        id="supertonic_f1",
        label_ko="수퍼톤 서연 (여성 · 자연스러운 기본)",
        engine="supertonic",
        voice_key="F1",
        gender="female",
        style_ko="로컬 Supertone 3 스튜디오 성우 · 가장 자연스러운 한국어 억양",
        recommended=True,
    ),
    VoicePreset(
        id="supertonic_m1",
        label_ko="수퍼톤 민준 (남성 · 차분한 팟캐스트)",
        engine="supertonic",
        voice_key="M1",
        gender="male",
        style_ko="로컬 Supertone 3 스튜디오 성우 · 안정적이고 신뢰감 있는 해설",
        recommended=True,
    ),
    VoicePreset(
        id="supertonic_f2",
        label_ko="수퍼톤 지수 (여성 · 밝은 튜터)",
        engine="supertonic",
        voice_key="F2",
        gender="female",
        style_ko="로컬 Supertone 3 스튜디오 성우 · 친근하고 또렷한 설명",
    ),
    VoicePreset(
        id="supertonic_m2",
        label_ko="수퍼톤 도현 (남성 · 부드러운 대화)",
        engine="supertonic",
        voice_key="M2",
        gender="male",
        style_ko="로컬 Supertone 3 스튜디오 성우 · 편안한 출퇴근 듣기용",
    ),
    VoicePreset(
        id="edge_hyunsu",
        label_ko="현수 멀티링구얼 (남성 · 한영 자연 발음)",
        engine="edge_tts",
        voice_key="ko-KR-HyunsuMultilingualNeural",
        gender="male",
        style_ko="Microsoft 2세대 신경망 · 영어 AI 용어가 섞인 문장에 강함",
    ),
    VoicePreset(
        id="edge_ava",
        label_ko="에이바 멀티링구얼 (여성 · 따뜻한 대화형)",
        engine="edge_tts",
        voice_key="en-US-AvaMultilingualNeural",
        gender="female",
        style_ko="Microsoft 2세대 신경망 · 부드럽고 친근한 다국어 톤",
    ),
    VoicePreset(
        id="edge_andrew",
        label_ko="앤드류 멀티링구얼 (남성 · 팟캐스트)",
        engine="edge_tts",
        voice_key="en-US-AndrewMultilingualNeural",
        gender="male",
        style_ko="Microsoft 2세대 신경망 · 차분하고 진중한 해설 톤",
    ),
)

VOICE_BY_ID: dict[str, VoicePreset] = {v.id: v for v in VOICE_PRESETS}
DEFAULT_VOICE_ID = "supertonic_f1"

_SUPERTONIC_LOCK = threading.Lock()
_SUPERTONIC_INSTANCE: Any = None


def list_voice_presets() -> list[dict[str, Any]]:
    return [asdict(v) for v in VOICE_PRESETS]


def normalize_script_for_natural_tts(raw_text: str) -> str:
    """Clean symbols and add natural breathing pauses so neural TTS reads smoothly."""
    text = clean_text_for_speech(raw_text)
    # Remove evidence tags and bracketed markers
    text = re.sub(r"\[[^\]]{1,40}\]", "", text)
    # Friendly pronunciation tweaks for common symbols
    text = text.replace("→", ", ").replace("·", ", ").replace("/", " 또는 ")
    text = re.sub(r"\bLv\.?\s*1\b", "레벨 1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bLv\.?\s*2\b", "레벨 2", text, flags=re.IGNORECASE)
    text = re.sub(r"\bLv\.?\s*3\b", "레벨 3", text, flags=re.IGNORECASE)
    text = re.sub(r"\bLv\.?\s*4\b", "레벨 4", text, flags=re.IGNORECASE)
    text = re.sub(r"\bLv\.?\s*5\b", "레벨 5", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:4500]


def _get_supertonic_engine() -> Any:
    global _SUPERTONIC_INSTANCE
    with _SUPERTONIC_LOCK:
        if _SUPERTONIC_INSTANCE is None:
            from supertonic import TTS

            _SUPERTONIC_INSTANCE = TTS(auto_download=True)
        return _SUPERTONIC_INSTANCE


def _synthesize_supertonic_sync(text: str, voice_key: str, speed: float, out_path: Path) -> int:
    tts = _get_supertonic_engine()
    style = tts.get_voice_style(voice_name=voice_key)
    safe_speed = max(0.8, min(1.4, float(speed)))
    wav, _duration = tts.synthesize(
        text=text,
        voice_style=style,
        total_steps=8,
        speed=safe_speed,
        silence_duration=0.32,
        lang="ko",
        verbose=False,
    )
    tts.save_audio(wav, str(out_path))
    return out_path.stat().st_size if out_path.exists() else 0


async def _synthesize_edge_multilingual(text: str, voice_key: str, speed: float, out_path: Path) -> int:
    pct = int(round((max(0.75, min(1.5, float(speed))) - 1.0) * 100))
    rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"
    comm = edge_tts.Communicate(text=text, voice=voice_key, rate=rate_str)
    await comm.save(str(out_path))
    return out_path.stat().st_size if out_path.exists() else 0


async def synthesize_natural_korean_audio(
    audio_slug: str,
    spoken_script_ko: str,
    voice_id: str = DEFAULT_VOICE_ID,
    speed: float = 1.0,
    force: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Synthesizes natural Korean audio with caching and graceful engine fallback ($0)."""
    cfg = settings or get_settings()
    cfg.audio_cache_dir.mkdir(parents=True, exist_ok=True)

    preset = VOICE_BY_ID.get(voice_id) or VOICE_BY_ID[DEFAULT_VOICE_ID]
    cleaned = normalize_script_for_natural_tts(spoken_script_ko)
    if not cleaned:
        return {"status": "empty_script", "filename": "", "audio_url": "", "size_bytes": 0, "voice_id": preset.id}

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_slug).strip("_")[:60]
    text_sig = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:8]
    speed_tag = str(round(max(0.8, min(1.4, float(speed))), 2)).replace(".", "p")
    ext = "wav" if preset.engine == "supertonic" else "mp3"
    filename = f"{safe_slug}__{preset.id}__{speed_tag}__{text_sig}.{ext}"
    out_path = cfg.audio_cache_dir / filename

    if out_path.exists() and out_path.stat().st_size > 2000 and not force:
        return {
            "status": "cached",
            "filename": filename,
            "audio_url": f"/api/v1/audio/{filename}",
            "size_bytes": out_path.stat().st_size,
            "voice_id": preset.id,
            "voice_label": preset.label_ko,
            "engine": preset.engine,
        }

    # Primary synthesis attempt
    if preset.engine == "supertonic":
        try:
            size = await asyncio.to_thread(
                _synthesize_supertonic_sync, cleaned, preset.voice_key, speed, out_path
            )
            if size > 2000:
                return {
                    "status": "generated",
                    "filename": filename,
                    "audio_url": f"/api/v1/audio/{filename}",
                    "size_bytes": size,
                    "voice_id": preset.id,
                    "voice_label": preset.label_ko,
                    "engine": "supertonic",
                }
        except Exception as exc:
            # Seamless fallback to 2nd-gen MultilingualNeural instead of robotic browser TTS
            fallback_preset = VOICE_BY_ID["edge_hyunsu"]
            fb_filename = f"{safe_slug}__{fallback_preset.id}__{speed_tag}__{text_sig}.mp3"
            fb_path = cfg.audio_cache_dir / fb_filename
            try:
                size = await _synthesize_edge_multilingual(cleaned, fallback_preset.voice_key, speed, fb_path)
                return {
                    "status": "generated_fallback_edge",
                    "filename": fb_filename,
                    "audio_url": f"/api/v1/audio/{fb_filename}",
                    "size_bytes": size,
                    "voice_id": fallback_preset.id,
                    "voice_label": fallback_preset.label_ko,
                    "engine": "edge_tts",
                    "fallback_reason": str(exc)[:140],
                }
            except Exception as exc2:
                return {
                    "status": "fallback_web_speech",
                    "filename": "",
                    "audio_url": "",
                    "size_bytes": 0,
                    "voice_id": preset.id,
                    "fallback_reason": f"{exc} | {exc2}"[:180],
                }

    # Edge 2nd-gen MultilingualNeural synthesis
    try:
        size = await _synthesize_edge_multilingual(cleaned, preset.voice_key, speed, out_path)
        return {
            "status": "generated",
            "filename": filename,
            "audio_url": f"/api/v1/audio/{filename}",
            "size_bytes": size,
            "voice_id": preset.id,
            "voice_label": preset.label_ko,
            "engine": "edge_tts",
        }
    except Exception as exc:
        return {
            "status": "fallback_web_speech",
            "filename": "",
            "audio_url": "",
            "size_bytes": 0,
            "voice_id": preset.id,
            "fallback_reason": str(exc)[:180],
        }
