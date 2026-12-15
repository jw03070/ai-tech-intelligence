/**
 * ADR-0001 & ADR-0003: Browser IndexedDB Persistence for PWA Offline Commute Pack & Sync Outbox.
 * Works completely offline when the home Windows PC is turned off during commutes.
 */

import type { CommutePack, OutboxEvent } from "./types";

const DB_NAME = "ai_tech_atlas_offline_v1";
const DB_VERSION = 1;
const PACK_STORE = "commute_pack";
const OUTBOX_STORE = "outbox_events";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === "undefined" || !("indexedDB" in window)) {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = window.indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(PACK_STORE)) {
        db.createObjectStore(PACK_STORE);
      }
      if (!db.objectStoreNames.contains(OUTBOX_STORE)) {
        db.createObjectStore(OUTBOX_STORE, { keyPath: "client_event_id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveCommutePackOffline(pack: CommutePack): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(PACK_STORE, "readwrite");
    tx.objectStore(PACK_STORE).put(pack, "latest");
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  // Warm Service Worker audio cache so MP3 plays offline in subways/cars
  if (pack.briefing.audio_url && "caches" in window) {
    try {
      const cache = await caches.open("atlas-commute-audio-v0.2");
      await cache.add(pack.briefing.audio_url);
    } catch {
      // Fallback gracefully to Web Speech Synthesis if audio cache fails
    }
  }
}

export async function loadCommutePackOffline(): Promise<CommutePack | null> {
  try {
    const db = await openDb();
    return await new Promise<CommutePack | null>((resolve, reject) => {
      const tx = db.transaction(PACK_STORE, "readonly");
      const req = tx.objectStore(PACK_STORE).get("latest");
      req.onsuccess = () => resolve((req.result as CommutePack) || null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function enqueueOfflineEvent(event: OutboxEvent): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(OUTBOX_STORE, "readwrite");
    tx.objectStore(OUTBOX_STORE).put(event);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listOfflineOutbox(): Promise<OutboxEvent[]> {
  try {
    const db = await openDb();
    return await new Promise<OutboxEvent[]>((resolve, reject) => {
      const tx = db.transaction(OUTBOX_STORE, "readonly");
      const req = tx.objectStore(OUTBOX_STORE).getAll();
      req.onsuccess = () => resolve((req.result as OutboxEvent[]) || []);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

export async function clearOfflineOutbox(ids: string[]): Promise<void> {
  if (!ids.length) return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(OUTBOX_STORE, "readwrite");
    const store = tx.objectStore(OUTBOX_STORE);
    for (const id of ids) store.delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function flushOfflineOutboxToServer(): Promise<{ synced: number; remaining: number }> {
  const events = await listOfflineOutbox();
  if (!events.length) return { synced: 0, remaining: 0 };
  const resp = await fetch("/api/v1/learning/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ events }),
  });
  if (!resp.ok) {
    throw new Error(`Sync failed HTTP ${resp.status}`);
  }
  await clearOfflineOutbox(events.map((e) => e.client_event_id));
  return { synced: events.length, remaining: 0 };
}

export function registerAtlasServiceWorker(): void {
  if (typeof window !== "undefined" && "serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {
      // Ignore SW registration error in restricted contexts
    });
  }
}

export async function hashOfflineChoice(questionId: number, choice: string): Promise<string> {
  const text = `atlas_v02:${questionId}:${choice.trim().toUpperCase()}`;
  const enc = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", enc);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("")
    .slice(0, 16);
}
