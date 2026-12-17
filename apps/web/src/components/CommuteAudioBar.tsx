"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  CloudDownload,
  Copy,
  Headphones,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Share2,
  SkipForward,
  SlidersHorizontal,
  WifiOff,
  X,
} from "lucide-react";

export interface AudioTrackItem {
  id: string;
  title: string;
  subtitle: string;
  audioUrl?: string;
  spokenScriptKo: string;
}

export interface VoicePresetItem {
  id: string;
  label_ko: string;
  engine: string;
  voice_key: string;
  gender: string;
  style_ko: string;
  recommended?: boolean;
}

const FALLBACK_VOICES: VoicePresetItem[] = [
  {
    id: "supertonic_f1",
    label_ko: "수퍼톤 서연 (여성 · 자연스러운 기본)",
    engine: "supertonic",
    voice_key: "F1",
    gender: "female",
    style_ko: "로컬 Supertone 3 스튜디오 성우 · 가장 자연스러운 한국어 억양",
    recommended: true,
  },
  {
    id: "supertonic_m1",
    label_ko: "수퍼톤 민준 (남성 · 차분한 팟캐스트)",
    engine: "supertonic",
    voice_key: "M1",
    gender: "male",
    style_ko: "로컬 Supertone 3 스튜디오 성우 · 안정적이고 신뢰감 있는 해설",
    recommended: true,
  },
  {
    id: "supertonic_f2",
    label_ko: "수퍼톤 지수 (여성 · 밝은 튜터)",
    engine: "supertonic",
    voice_key: "F2",
    gender: "female",
    style_ko: "로컬 Supertone 3 스튜디오 성우 · 친근하고 또렷한 설명",
  },
  {
    id: "supertonic_m2",
    label_ko: "수퍼톤 도현 (남성 · 부드러운 대화)",
    engine: "supertonic",
    voice_key: "M2",
    gender: "male",
    style_ko: "로컬 Supertone 3 스튜디오 성우 · 편안한 출퇴근 듣기용",
  },
  {
    id: "edge_hyunsu",
    label_ko: "현수 멀티링구얼 (남성 · 한영 자연 발음)",
    engine: "edge_tts",
    voice_key: "ko-KR-HyunsuMultilingualNeural",
    gender: "male",
    style_ko: "Microsoft 2세대 신경망 · 영어 AI 용어가 섞인 문장에 강함",
  },
  {
    id: "edge_ava",
    label_ko: "에이바 멀티링구얼 (여성 · 따뜻한 대화형)",
    engine: "edge_tts",
    voice_key: "en-US-AvaMultilingualNeural",
    gender: "female",
    style_ko: "Microsoft 2세대 신경망 · 부드럽고 친근한 다국어 톤",
  },
  {
    id: "edge_andrew",
    label_ko: "앤드류 멀티링구얼 (남성 · 팟캐스트)",
    engine: "edge_tts",
    voice_key: "en-US-AndrewMultilingualNeural",
    gender: "male",
    style_ko: "Microsoft 2세대 신경망 · 차분하고 진중한 해설 톤",
  },
];

interface CommuteAudioBarProps {
  tracks: AudioTrackItem[];
  activeIndex: number;
  onSelectIndex: (idx: number) => void;
  oneTapVoicePrompt: string;
  isOfflineMode: boolean;
  offlinePackTimestamp: string | null;
  pendingOutboxCount: number;
  syncingPack: boolean;
  onSyncCommutePack: () => Promise<void>;
  autoPlaySignal?: number;
}

export default function CommuteAudioBar({
  tracks,
  activeIndex,
  onSelectIndex,
  oneTapVoicePrompt,
  isOfflineMode,
  offlinePackTimestamp,
  pendingOutboxCount,
  syncingPack,
  onSyncCommutePack,
  autoPlaySignal = 0,
}: CommuteAudioBarProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [synthesizing, setSynthesizing] = useState(false);
  const [usingWebSpeech, setUsingWebSpeech] = useState(false);
  const [promptModalOpen, setPromptModalOpen] = useState(false);
  const [voiceModalOpen, setVoiceModalOpen] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const [voices, setVoices] = useState<VoicePresetItem[]>(FALLBACK_VOICES);
  const [selectedVoiceId, setSelectedVoiceId] = useState<string>("supertonic_f1");
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [audioUrlCache, setAudioUrlCache] = useState<Record<string, string>>({});

  const currentTrack = tracks[activeIndex] || tracks[0] || null;
  const activeVoiceObj = voices.find((v) => v.id === selectedVoiceId) || voices[0];

  // Restore saved voice preference & fetch live catalog
  useEffect(() => {
    if (typeof window !== "undefined") {
      const savedVoice = window.localStorage.getItem("atlas_tts_voice_id");
      const savedSpeed = window.localStorage.getItem("atlas_tts_speed");
      if (savedVoice) setSelectedVoiceId(savedVoice);
      if (savedSpeed && !Number.isNaN(Number(savedSpeed))) setPlaybackSpeed(Number(savedSpeed));
    }
    fetch("/api/v1/audio/voices")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.voices?.length) setVoices(data.voices);
      })
      .catch(() => {});
  }, []);

  const stopAll = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setPlaying(false);
    setUsingWebSpeech(false);
  }, []);

  const playWebSpeechFallback = useCallback((text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "ko-KR";
    utter.rate = playbackSpeed;
    utter.onend = () => {
      setPlaying(false);
      setUsingWebSpeech(false);
    };
    setUsingWebSpeech(true);
    setPlaying(true);
    window.speechSynthesis.speak(utter);
  }, [playbackSpeed]);

  const playTrackWithNaturalVoice = useCallback(
    async (track: AudioTrackItem, voiceIdOverride?: string, speedOverride?: number) => {
      stopAll();
      const vId = voiceIdOverride || selectedVoiceId;
      const spd = speedOverride ?? playbackSpeed;
      const cacheKey = `${track.id}__${vId}__${spd}`;
      let resolvedUrl = audioUrlCache[cacheKey];

      // Always synthesize real studio neural audio when online so we NEVER fall back to robotic device TTS!
      if (!resolvedUrl && !isOfflineMode && track.spokenScriptKo) {
        setSynthesizing(true);
        try {
          const res = await fetch("/api/v1/audio/synthesize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              slug: track.id,
              text: track.spokenScriptKo,
              voice_id: vId,
              speed: spd,
            }),
          });
          if (res.ok) {
            const data = await res.json();
            if (data.audio_url) {
              resolvedUrl = data.audio_url;
              setAudioUrlCache((prev) => ({ ...prev, [cacheKey]: data.audio_url }));
            }
          }
        } catch {
          // Will try track.audioUrl or offline fallback below
        } finally {
          setSynthesizing(false);
        }
      }

      if (!resolvedUrl && track.audioUrl) {
        resolvedUrl = track.audioUrl;
      }

      if (resolvedUrl && audioRef.current) {
        try {
          audioRef.current.src = resolvedUrl;
          audioRef.current.playbackRate = 1.0;
          await audioRef.current.play();
          setUsingWebSpeech(false);
          setPlaying(true);
          return;
        } catch {
          // If mobile browser blocks async autoplay, keep studio audio ready for 1-tap Play instead of robotic TTS!
          setUsingWebSpeech(false);
          setPlaying(false);
          return;
        }
      }

      if (isOfflineMode && track.spokenScriptKo) {
        playWebSpeechFallback(track.spokenScriptKo);
      }
    },
    [audioUrlCache, isOfflineMode, playbackSpeed, playWebSpeechFallback, selectedVoiceId, stopAll]
  );

  // Trigger instant playback when Study lesson "음성 듣기" is clicked
  const lastSignalRef = useRef(0);
  useEffect(() => {
    if (autoPlaySignal > 0 && autoPlaySignal !== lastSignalRef.current && currentTrack) {
      lastSignalRef.current = autoPlaySignal;
      playTrackWithNaturalVoice(currentTrack).catch(() => {});
    }
  }, [autoPlaySignal, currentTrack, playTrackWithNaturalVoice]);

  const togglePlay = async () => {
    if (!currentTrack || synthesizing) return;
    if (playing) {
      stopAll();
      return;
    }
    await playTrackWithNaturalVoice(currentTrack);
  };

  const nextTrack = useCallback(() => {
    if (!tracks.length) return;
    stopAll();
    onSelectIndex((activeIndex + 1) % tracks.length);
  }, [activeIndex, onSelectIndex, stopAll, tracks.length]);

  const handleSelectVoice = (newVoiceId: string) => {
    setSelectedVoiceId(newVoiceId);
    if (typeof window !== "undefined") {
      window.localStorage.setItem("atlas_tts_voice_id", newVoiceId);
    }
    if (playing && currentTrack) {
      playTrackWithNaturalVoice(currentTrack, newVoiceId, playbackSpeed).catch(() => {});
    }
  };

  const handleSelectSpeed = (newSpeed: number) => {
    setPlaybackSpeed(newSpeed);
    if (typeof window !== "undefined") {
      window.localStorage.setItem("atlas_tts_speed", String(newSpeed));
    }
    if (playing && currentTrack) {
      playTrackWithNaturalVoice(currentTrack, selectedVoiceId, newSpeed).catch(() => {});
    }
  };

  // ADR-0003: MediaSession API for Car Bluetooth & Earbud Hardware Controls
  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator) || !currentTrack) return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title: currentTrack.title,
      artist: activeVoiceObj?.label_ko || "AI Tech Atlas Studio",
      album: currentTrack.subtitle,
    });
    navigator.mediaSession.setActionHandler("play", () => {
      playTrackWithNaturalVoice(currentTrack).catch(() => {});
    });
    navigator.mediaSession.setActionHandler("pause", () => stopAll());
    navigator.mediaSession.setActionHandler("nexttrack", () => nextTrack());
    navigator.mediaSession.setActionHandler("previoustrack", () => {
      if (!tracks.length) return;
      stopAll();
      onSelectIndex((activeIndex - 1 + tracks.length) % tracks.length);
    });
  }, [activeIndex, activeVoiceObj, currentTrack, nextTrack, onSelectIndex, playTrackWithNaturalVoice, stopAll, tracks.length]);

  const handleCopyPrompt = async () => {
    try {
      await navigator.clipboard.writeText(oneTapVoicePrompt);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 1800);
    } catch {
      setPromptModalOpen(true);
    }
  };

  const handleSharePrompt = async () => {
    if (typeof navigator !== "undefined" && navigator.share) {
      try {
        await navigator.share({
          title: "AI Tech Atlas 출퇴근 음성 튜터 패킷",
          text: oneTapVoicePrompt,
        });
        return;
      } catch {
        // Fallback to modal
      }
    }
    setPromptModalOpen(true);
  };

  return (
    <>
      <audio ref={audioRef} onEnded={() => setPlaying(false)} className="hidden" />
      <div className="fixed bottom-[calc(57px+env(safe-area-inset-bottom,0px))] inset-x-0 lg:static lg:sticky lg:top-0 z-30 border-t lg:border-t-0 lg:border-b border-zinc-200/80 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-3 sm:px-5 py-1.5 shadow-[0_-2px_10px_rgba(15,23,42,0.03)]">
        <div className="max-w-[1600px] mx-auto flex items-center justify-between gap-2">
          {/* Audio Player Controls (sleek 1-row mobile layout) */}
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <button
              type="button"
              onClick={togglePlay}
              disabled={!currentTrack || synthesizing}
              aria-label={playing ? "일시정지" : "브리핑 재생"}
              className="shrink-0 w-10 h-10 sm:w-11 sm:h-11 rounded-full bg-emerald-500 hover:bg-emerald-400 text-white flex items-center justify-center shadow-sm transition-colors disabled:opacity-60"
            >
              {synthesizing ? (
                <Loader2 className="w-4 h-4 sm:w-5 sm:h-5 animate-spin" />
              ) : playing ? (
                <Pause className="w-4 h-4 sm:w-5 sm:h-5" />
              ) : (
                <Play className="w-4 h-4 sm:w-5 sm:h-5 ml-0.5" />
              )}
            </button>
            <button
              type="button"
              onClick={nextTrack}
              disabled={tracks.length <= 1}
              aria-label="다음 트랙"
              className="hidden sm:flex shrink-0 w-9 h-9 rounded-full bg-zinc-200/80 dark:bg-zinc-800 hover:bg-zinc-300 dark:hover:bg-zinc-700 items-center justify-center transition-colors disabled:opacity-40"
            >
              <SkipForward className="w-4 h-4" />
            </button>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 text-[13px] sm:text-xs font-semibold truncate">
                <Headphones className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                <span className="truncate">
                  {synthesizing
                    ? "자연스러운 성우 음성 준비 중..."
                    : currentTrack
                    ? currentTrack.title
                    : "출퇴근 오디오"}
                </span>
                {usingWebSpeech && (
                  <span className="text-[11px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400 shrink-0">
                    오프라인 기기 TTS
                  </span>
                )}
              </div>
              <div className="text-xs text-zinc-500 dark:text-zinc-400 truncate hidden sm:block">
                {activeVoiceObj?.label_ko} · {playbackSpeed}x · {currentTrack ? currentTrack.subtitle : ""}
              </div>
            </div>
          </div>

          {/* Voice Selector + Commute Pack + Voice Packet */}
          <div className="flex items-center gap-1.5 shrink-0">
            {isOfflineMode && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-amber-500/15 text-amber-400 border border-amber-500/30">
                <WifiOff className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">오프라인</span>
              </span>
            )}
            <button
              type="button"
              onClick={() => setVoiceModalOpen(true)}
              aria-label="성우 목소리 및 속도 선택"
              title="성우 목소리 및 속도 선택"
              className="inline-flex items-center gap-1.5 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-bold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35 hover:bg-emerald-500/25 transition-colors"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>성우</span>
            </button>
            <button
              type="button"
              onClick={() => onSyncCommutePack()}
              disabled={syncingPack}
              aria-label="출퇴근 팩 저장"
              title="오프라인 출퇴근 팩 저장"
              className="inline-flex items-center gap-1.5 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50 transition-colors"
            >
              {syncingPack ? (
                <RefreshCw className="w-4 h-4 animate-spin text-emerald-500" />
              ) : (
                <CloudDownload className="w-4 h-4 text-emerald-500" />
              )}
              <span className="hidden sm:inline">
                {offlinePackTimestamp ? "팩 갱신" : "출퇴근 팩 저장"}
              </span>
              {pendingOutboxCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-400 text-[11px]">
                  {pendingOutboxCount}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={handleSharePrompt}
              aria-label="외부 음성 비서 패킷 공유"
              className="inline-flex items-center gap-1.5 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold bg-purple-500/15 text-purple-700 dark:text-purple-300 border border-purple-500/30 hover:bg-purple-500/25 transition-colors"
            >
              <Share2 className="w-4 h-4" />
              <span className="hidden md:inline">음성 비서 패킷</span>
            </button>
          </div>
        </div>
      </div>

      {/* Natural Voice & Speed Picker Bottom-Sheet Modal */}
      {voiceModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-end sm:items-center justify-center p-0 sm:p-4"
          onClick={() => setVoiceModalOpen(false)}
        >
          <div
            className="w-full sm:max-w-lg max-h-[85vh] rounded-t-3xl sm:rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 flex flex-col overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold">🎙️ 자연스러운 AI 성우 & 속도 설정</h3>
                <p className="text-xs text-zinc-500 mt-0.5">
                  국내 수퍼톤(Supertonic 3) 로컬 성우와 2세대 멀티링구얼 신경망 음성 ($0)
                </p>
              </div>
              <button
                type="button"
                onClick={() => setVoiceModalOpen(false)}
                className="p-2 rounded-xl hover:bg-zinc-200 dark:hover:bg-zinc-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-4 overflow-y-auto space-y-4">
              {/* Speed Selector */}
              <div className="space-y-2">
                <div className="text-xs font-bold text-zinc-500">말하기 속도</div>
                <div className="grid grid-cols-4 gap-2">
                  {[
                    [0.9, "0.9x 느림"],
                    [1.0, "1.0x 보통"],
                    [1.1, "1.1x 약간빠름"],
                    [1.2, "1.2x 빠름"],
                  ].map(([spd, lbl]) => (
                    <button
                      key={String(spd)}
                      type="button"
                      onClick={() => handleSelectSpeed(Number(spd))}
                      className={`py-2.5 min-h-[44px] rounded-xl text-xs font-bold border transition-colors ${
                        playbackSpeed === spd
                          ? "bg-emerald-500 text-zinc-950 border-emerald-400"
                          : "bg-zinc-100 dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              {/* Voice Presets */}
              <div className="space-y-2">
                <div className="text-xs font-bold text-zinc-500">성우 목소리 선택 (선택 즉시 적용)</div>
                <div className="space-y-2">
                  {voices.map((v) => {
                    const selected = v.id === selectedVoiceId;
                    return (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() => {
                          handleSelectVoice(v.id);
                          setVoiceModalOpen(false);
                        }}
                        className={`w-full text-left p-3.5 rounded-2xl border transition-colors ${
                          selected
                            ? "bg-emerald-500/15 border-emerald-500 text-emerald-700 dark:text-emerald-200"
                            : "bg-zinc-50 dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-bold">{v.label_ko}</span>
                          <span
                            className={`text-[11px] font-bold px-2 py-0.5 rounded-full shrink-0 ${
                              v.engine === "supertonic"
                                ? "bg-emerald-500/20 text-emerald-600 dark:text-emerald-300"
                                : "bg-sky-500/20 text-sky-600 dark:text-sky-300"
                            }`}
                          >
                            {v.engine === "supertonic" ? "Supertone 3 로컬" : "2세대 멀티링구얼"}
                          </span>
                        </div>
                        <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{v.style_ko}</p>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* One-Tap External Voice Assistant Context Modal (ADR-0003 Mode B) */}
      {promptModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-xl rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 shadow-2xl overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
              <div>
                <h3 className="text-sm font-semibold">외부 음성 비서(ChatGPT Voice / Gemini Live) 원탭 컨텍스트 패킷</h3>
                <p className="text-xs text-zinc-500">집 PC가 꺼진 출퇴근길에도 붙여넣기 한 번으로 브리핑 토론·구술시험을 시작할 수 있습니다.</p>
              </div>
              <button type="button" onClick={() => setPromptModalOpen(false)} className="p-1.5 rounded-lg hover:bg-zinc-800">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4">
              <textarea
                readOnly
                value={oneTapVoicePrompt}
                rows={11}
                className="w-full rounded-xl p-3 text-xs font-mono bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-zinc-800 dark:text-zinc-200"
              />
              <div className="mt-3 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={handleCopyPrompt}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
                >
                  {copiedPrompt ? <Check className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
                  {copiedPrompt ? "클립보드에 복사됨!" : "프롬프트 복사"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
