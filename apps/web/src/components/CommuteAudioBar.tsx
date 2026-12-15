"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Check,
  CloudDownload,
  Copy,
  Headphones,
  Pause,
  Play,
  RefreshCw,
  Share2,
  SkipForward,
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
}: CommuteAudioBarProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [usingWebSpeech, setUsingWebSpeech] = useState(false);
  const [promptModalOpen, setPromptModalOpen] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const currentTrack = tracks[activeIndex] || tracks[0] || null;

  const stopAll = () => {
    if (audioRef.current) {
      audioRef.current.pause();
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setPlaying(false);
    setUsingWebSpeech(false);
  };

  const playWebSpeech = (text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "ko-KR";
    utter.rate = 1.05;
    utter.onend = () => {
      setPlaying(false);
      setUsingWebSpeech(false);
    };
    setUsingWebSpeech(true);
    setPlaying(true);
    window.speechSynthesis.speak(utter);
  };

  const togglePlay = async () => {
    if (!currentTrack) return;
    if (playing) {
      stopAll();
      return;
    }
    if (currentTrack.audioUrl && audioRef.current) {
      try {
        audioRef.current.src = currentTrack.audioUrl;
        await audioRef.current.play();
        setUsingWebSpeech(false);
        setPlaying(true);
        return;
      } catch {
        // Fallback smoothly to browser Web Speech TTS if offline audio unavailable
      }
    }
    playWebSpeech(currentTrack.spokenScriptKo);
  };

  const nextTrack = () => {
    if (!tracks.length) return;
    stopAll();
    onSelectIndex((activeIndex + 1) % tracks.length);
  };

  // ADR-0003: MediaSession API for Car Bluetooth & Earbud Hardware Controls
  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator) || !currentTrack) return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title: currentTrack.title,
      artist: "AI Tech Atlas Commute Voice Studio",
      album: currentTrack.subtitle,
    });
    navigator.mediaSession.setActionHandler("play", () => {
      togglePlay().catch(() => {});
    });
    navigator.mediaSession.setActionHandler("pause", () => stopAll());
    navigator.mediaSession.setActionHandler("nexttrack", () => nextTrack());
    navigator.mediaSession.setActionHandler("previoustrack", () => {
      if (!tracks.length) return;
      stopAll();
      onSelectIndex((activeIndex - 1 + tracks.length) % tracks.length);
    });
  }, [currentTrack, activeIndex, tracks.length]);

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
      <div className="sticky top-0 z-30 border-b border-zinc-200 dark:border-zinc-800/90 bg-white/90 dark:bg-zinc-950/90 backdrop-blur-md px-3 sm:px-5 py-2">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-2">
          {/* Audio Player Controls (large >=44px touch targets for commute safety) */}
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <button
              type="button"
              onClick={togglePlay}
              disabled={!currentTrack}
              aria-label={playing ? "일시정지" : "브리핑 재생"}
              className="shrink-0 w-11 h-11 rounded-full bg-emerald-500 hover:bg-emerald-400 text-zinc-950 flex items-center justify-center shadow-sm transition-colors disabled:opacity-40"
            >
              {playing ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5 ml-0.5" />}
            </button>
            <button
              type="button"
              onClick={nextTrack}
              disabled={tracks.length <= 1}
              aria-label="다음 트랙"
              className="shrink-0 w-9 h-9 rounded-full bg-zinc-200/80 dark:bg-zinc-800 hover:bg-zinc-300 dark:hover:bg-zinc-700 flex items-center justify-center transition-colors disabled:opacity-40"
            >
              <SkipForward className="w-4 h-4" />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-xs font-semibold truncate">
                <Headphones className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{currentTrack ? currentTrack.title : "출퇴근 오디오 대기 중"}</span>
                {usingWebSpeech && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 shrink-0">
                    기기 TTS
                  </span>
                )}
              </div>
              <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate">
                {currentTrack ? currentTrack.subtitle : "Offline Commute Pack을 동기화하세요"}
              </div>
            </div>
          </div>

          {/* Offline Commute Pack & External Voice AI Actions */}
          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            {isOfflineMode && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-[11px] font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30">
                <WifiOff className="w-3 h-3" /> 오프라인 팩 동작 중
              </span>
            )}
            <button
              type="button"
              onClick={() => onSyncCommutePack()}
              disabled={syncingPack}
              title="PC 종료 전 출퇴근용 오디오·문서·퀴즈 번들을 스마트폰에 저장"
              className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg text-xs font-medium bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50 transition-colors"
            >
              {syncingPack ? (
                <RefreshCw className="w-3.5 h-3.5 animate-spin text-emerald-400" />
              ) : (
                <CloudDownload className="w-3.5 h-3.5 text-emerald-400" />
              )}
              <span className="hidden sm:inline">
                {offlinePackTimestamp ? "출퇴근 팩 갱신" : "출퇴근 팩 저장"}
              </span>
              {pendingOutboxCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-300 text-[10px]">
                  미동기화 {pendingOutboxCount}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={handleSharePrompt}
              className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg text-xs font-medium bg-purple-500/15 text-purple-700 dark:text-purple-300 border border-purple-500/30 hover:bg-purple-500/25 transition-colors"
            >
              <Share2 className="w-3.5 h-3.5" />
              <span className="hidden md:inline">외부 음성 비서 패킷</span>
            </button>
          </div>
        </div>
      </div>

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
