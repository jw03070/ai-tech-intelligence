"use client";

import React, { useEffect, useState } from "react";
import { Check, Copy, Download, MoreVertical, PlusSquare, Share, Smartphone, X } from "lucide-react";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}

interface AddToHomeScreenProps {
  variant?: "header" | "tile";
  onToast?: (msg: string) => void;
}

export default function AddToHomeScreenButton({
  variant = "header",
  onToast,
}: AddToHomeScreenProps) {
  const [deferredPrompt, setDeferredPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isStandalone, setIsStandalone] = useState(false);
  const [isIOS, setIsIOS] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [copiedUrl, setCopiedUrl] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const standalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      (window.navigator as unknown as { standalone?: boolean }).standalone === true;
    setIsStandalone(standalone);

    const ua = window.navigator.userAgent.toLowerCase();
    setIsIOS(/iphone|ipad|ipod/.test(ua));

    const handleBeforeInstall = (e: Event) => {
      e.preventDefault();
      setDeferredPrompt(e as BeforeInstallPromptEvent);
    };
    const handleInstalled = () => {
      setIsStandalone(true);
      setDeferredPrompt(null);
      setGuideOpen(false);
      onToast?.("홈 화면에 AI Atlas 앱이 설치되었습니다!");
    };

    window.addEventListener("beforeinstallprompt", handleBeforeInstall);
    window.addEventListener("appinstalled", handleInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", handleBeforeInstall);
      window.removeEventListener("appinstalled", handleInstalled);
    };
  }, [onToast]);

  const handleInstallClick = async () => {
    if (isStandalone) {
      onToast?.("이미 홈 화면 앱 모드로 실행 중입니다!");
      return;
    }
    if (deferredPrompt) {
      try {
        await deferredPrompt.prompt();
        const choice = await deferredPrompt.userChoice;
        if (choice.outcome === "accepted") {
          setDeferredPrompt(null);
          return;
        }
      } catch {
        // Fall through to clean visual guide
      }
    }
    setGuideOpen(true);
  };

  const handleCopyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.origin);
      setCopiedUrl(true);
      setTimeout(() => setCopiedUrl(false), 1800);
    } catch {
      // ignore
    }
  };

  const triggerButton =
    variant === "tile" ? (
      <button
        type="button"
        onClick={handleInstallClick}
        className="p-4 rounded-2xl bg-gradient-to-br from-emerald-500/15 to-teal-500/10 border border-emerald-500/35 hover:border-emerald-400 active:scale-[0.98] transition-all text-left flex flex-col justify-between min-h-[104px]"
      >
        <div className="flex items-center justify-between">
          <span className="w-9 h-9 rounded-xl bg-emerald-500 text-zinc-950 flex items-center justify-center shadow-sm">
            <Smartphone className="w-5 h-5" />
          </span>
          <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-600 dark:text-emerald-300">
            {isStandalone ? "설치됨" : "PWA"}
          </span>
        </div>
        <div className="mt-2">
          <div className="text-[15px] font-bold leading-snug">
            {isStandalone ? "앱 실행 중" : "홈 화면 추가"}
          </div>
          <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
            {isStandalone ? "설치 완료 ✓" : "어플처럼 1탭 실행"}
          </div>
        </div>
      </button>
    ) : (
      <button
        type="button"
        onClick={handleInstallClick}
        aria-label="홈 화면에 추가"
        title="홈 화면에 앱처럼 추가"
        className={`inline-flex items-center gap-1 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold border transition-colors ${
          isStandalone
            ? "bg-zinc-100 dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800 text-zinc-500"
            : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35 hover:bg-emerald-500/25"
        }`}
      >
        <Download className="w-3.5 h-3.5" />
        <span>{isStandalone ? "앱" : "앱 설치"}</span>
      </button>
    );

  return (
    <>
      {triggerButton}

      {guideOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-end sm:items-center justify-center p-0 sm:p-4"
          onClick={() => setGuideOpen(false)}
        >
          <div
            className="w-full sm:max-w-md rounded-t-3xl sm:rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="w-8 h-8 rounded-xl bg-emerald-500 text-zinc-950 flex items-center justify-center">
                  <Smartphone className="w-4 h-4" />
                </span>
                <h3 className="text-base font-bold">홈 화면에 앱처럼 추가하기</h3>
              </div>
              <button
                type="button"
                onClick={() => setGuideOpen(false)}
                className="p-2 rounded-xl hover:bg-zinc-200 dark:hover:bg-zinc-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {isIOS ? (
              <div className="space-y-2.5 text-sm">
                <div className="p-3.5 rounded-2xl bg-zinc-100 dark:bg-zinc-900 flex items-center gap-3">
                  <span className="w-8 h-8 rounded-xl bg-sky-500/20 text-sky-500 flex items-center justify-center shrink-0">
                    <Share className="w-4 h-4" />
                  </span>
                  <div>
                    <div className="font-bold">1. Safari 하단 &apos;공유&apos; 버튼 터치</div>
                    <div className="text-xs text-zinc-500">네모 위로 화살표 아이콘</div>
                  </div>
                </div>
                <div className="p-3.5 rounded-2xl bg-zinc-100 dark:bg-zinc-900 flex items-center gap-3">
                  <span className="w-8 h-8 rounded-xl bg-emerald-500/20 text-emerald-500 flex items-center justify-center shrink-0">
                    <PlusSquare className="w-4 h-4" />
                  </span>
                  <div>
                    <div className="font-bold">2. &apos;홈 화면에 추가&apos; → &apos;추가&apos;</div>
                    <div className="text-xs text-zinc-500">바탕화면에 AI Atlas 앱 아이콘 생성</div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-2.5 text-sm">
                <div className="p-3.5 rounded-2xl bg-zinc-100 dark:bg-zinc-900 flex items-center gap-3">
                  <span className="w-8 h-8 rounded-xl bg-sky-500/20 text-sky-500 flex items-center justify-center shrink-0">
                    <MoreVertical className="w-4 h-4" />
                  </span>
                  <div>
                    <div className="font-bold">1. 브라우저 우측 상단 메뉴(⋮) 터치</div>
                    <div className="text-xs text-zinc-500">Chrome · 삼성 인터넷 브라우저 권장</div>
                  </div>
                </div>
                <div className="p-3.5 rounded-2xl bg-zinc-100 dark:bg-zinc-900 flex items-center gap-3">
                  <span className="w-8 h-8 rounded-xl bg-emerald-500/20 text-emerald-500 flex items-center justify-center shrink-0">
                    <PlusSquare className="w-4 h-4" />
                  </span>
                  <div>
                    <div className="font-bold">2. &apos;앱 설치&apos; 또는 &apos;홈 화면에 추가&apos;</div>
                    <div className="text-xs text-zinc-500">전체화면 어플처럼 1탭으로 실행됩니다</div>
                  </div>
                </div>
              </div>
            )}

            <div className="pt-1 flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={handleCopyLink}
                className="flex-1 min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl text-xs font-bold bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
              >
                {copiedUrl ? <Check className="w-4 h-4 text-emerald-500" /> : <Copy className="w-4 h-4" />}
                {copiedUrl ? "고정 주소 복사됨" : "고정 주소 복사"}
              </button>
              <button
                type="button"
                onClick={() => setGuideOpen(false)}
                className="px-5 min-h-[44px] rounded-xl text-xs font-bold bg-emerald-500 text-zinc-950"
              >
                확인
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
