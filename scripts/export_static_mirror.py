"""C-3 / Phase 7: ADR-0005 Compliant Static Cloud Mirror Generator ($0).

Exports a 100% read-only, zero-personal-data static snapshot (HTML + JSON) of:
- All Study curriculum topics & approved documents (Lv.1..Lv.5)
- Frontier Model Technical Report Tracker
- Latest Daily AI Briefing & Top-tier Conference / Radar highlights
- Plain-Korean AI Glossary

Strictly excludes all personal user data (assessments, scores, attempts, skill_states,
review_tasks, tokens, .env, knowledge/drafts) per ADR-0005.
Output directory (`data/static_mirror/` by default) can be deployed directly to
GitHub Pages, Cloudflare Pages, or Netlify Drop so you can study even when your PC is OFF.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from apps.api.config import get_settings
from apps.api.db import db_session, utc_now_iso
from apps.api.services.frontier_tracker import FRONTIER_MODEL_REPORTS
from apps.api.services.insight_service import generate_daily_briefing

STATIC_MIRROR_HTML = """<!doctype html>
<html lang="ko" class="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
  <title>AI Tech Atlas — Static Cloud Mirror</title>
  <style>
    :root { --bg:#09090b; --card:#18181b; --border:#27272a; --text:#f4f4f5; --muted:#a1a1aa; --accent:#10b981; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Pretendard","Segoe UI",sans-serif; background:var(--bg); color:var(--text); line-height:1.7; word-break:keep-all; }
    header { position:sticky; top:0; z-index:20; background:rgba(9,9,11,.94); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:12px 16px; display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .brand { font-weight:800; font-size:16px; display:flex; align-items:center; gap:8px; }
    .logo { width:28px; height:28px; border-radius:8px; background:linear-gradient(135deg,#10b981,#0d9488); color:#09090b; display:inline-flex; align-items:center; justify-content:center; font-weight:900; }
    .pill { font-size:11px; padding:4px 10px; border-radius:999px; background:rgba(16,185,129,.15); color:#34d399; font-weight:700; }
    main { max-width:860px; margin:0 auto; padding:16px; }
    input[type=search] { width:100%; padding:12px 14px; border-radius:14px; border:1px solid var(--border); background:var(--card); color:var(--text); font-size:14px; margin-bottom:14px; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin-bottom:16px; }
    @media (min-width:640px){ .grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
    .tile { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:14px; text-align:left; color:var(--text); cursor:pointer; }
    .tile.active { border-color:var(--accent); box-shadow:0 0 0 1px var(--accent); }
    .list { background:var(--card); border:1px solid var(--border); border-radius:16px; overflow:hidden; margin-bottom:16px; }
    .row { width:100%; background:none; border:none; border-bottom:1px solid var(--border); color:var(--text); padding:13px 14px; text-align:left; display:flex; align-items:center; justify-content:space-between; gap:10px; cursor:pointer; font-size:14px; font-weight:600; }
    .row:last-child { border-bottom:none; }
    .code { font-family:monospace; font-size:11px; padding:2px 7px; border-radius:6px; background:#27272a; color:#34d399; flex-shrink:0; }
    .reader { background:var(--card); border:1px solid var(--border); border-radius:18px; padding:18px; }
    .btn { border:1px solid var(--border); background:#27272a; color:var(--text); border-radius:10px; padding:8px 12px; font-size:12px; font-weight:700; cursor:pointer; }
    .btn.primary { background:var(--accent); color:#09090b; border-color:var(--accent); }
    .tabs { display:flex; gap:6px; overflow-x:auto; margin:12px 0; }
    pre { background:#09090b; border:1px solid var(--border); border-radius:12px; padding:12px; overflow-x:auto; font-size:12px; color:#d4d4d8; }
    .meta { font-size:12px; color:var(--muted); }
    .md h2 { font-size:17px; margin-top:20px; color:#34d399; }
    .md h3 { font-size:15px; margin-top:16px; }
    .md blockquote { border-left:3px solid var(--accent); margin:10px 0; padding:6px 12px; background:rgba(16,185,129,.08); border-radius:0 10px 10px 0; }
  </style>
</head>
<body>
  <header>
    <div class="brand"><span class="logo">A</span> AI Tech Atlas</div>
    <span class="pill" id="metaBadge">Static Mirror</span>
  </header>
  <main id="app">스냅샷 불러오는 중...</main>
  <script>
    const SECTORS = [
      { id:"LLM_Basic", label:"⚡ LLM Basic" },
      { id:"Foundations", label:"📐 LLM 수학·기초" },
      { id:"LLM_Core", label:"🧠 LLM Core" },
      { id:"LLM_Applications", label:"🛠️ LLM Apps" },
      { id:"AI_Systems", label:"⚙️ AI Systems" },
      { id:"AI_Hardware", label:"🖥️ AI Hardware" }
    ];
    let DATA = null, sector = "LLM_Basic", search = "", activeSlug = null, activeLv = 1;

    function esc(s){ return String(s||"").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
    function simpleMd(md){
      let html = esc(md||"")
        .replace(/```[a-z]*\\n([\\s\\S]*?)```/g, '<pre><code>$1</code></pre>')
        .replace(/^### (.+)$/gm, '<h3>$1</h3>')
        .replace(/^## (.+)$/gm, '<h2>$1</h2>')
        .replace(/^> (.+)$/gm, '<blockquote>$1</blockquote>')
        .replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>')
        .replace(/^- (.+)$/gm, '<li>$1</li>')
        .replace(/\\n\\n/g, '<br/><br/>');
      return html;
    }

    function render(){
      const root = document.getElementById("app");
      if(!DATA) return;
      document.getElementById("metaBadge").textContent = `${DATA.stats.topics_count}토픽 · 정적 미러`;
      if(activeSlug){
        const topic = DATA.topics.find(t => t.slug === activeSlug);
        const docs = (topic && topic.documents) || [];
        const doc = docs.find(d => d.level === activeLv) || docs[0];
        root.innerHTML = `
          <div style="margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;">
            <button class="btn" onclick="activeSlug=null;render();">← 목록으로</button>
            <span class="meta">${esc(topic.module_code)} · ${esc(topic.domain_label)}</span>
          </div>
          <div class="reader">
            <div class="tabs">
              ${docs.map(d => `<button class="btn ${doc && d.level===doc.level?'primary':''}" onclick="activeLv=${d.level};render();">Lv.${d.level}</button>`).join("")}
            </div>
            <h1 style="font-size:19px;margin:8px 0 14px;">${esc(doc ? doc.title : topic.name_ko)}</h1>
            <div class="md">${doc ? simpleMd(doc.body_markdown) : "문서 없음"}</div>
          </div>`;
        return;
      }
      const q = search.trim().toLowerCase();
      const filtered = q
        ? DATA.topics.filter(t => (t.name_ko + " " + t.slug + " " + t.module_code).toLowerCase().includes(q))
        : DATA.topics.filter(t => t.domain_code === sector);

      root.innerHTML = `
        <input type="search" placeholder="토픽 검색 (예: 역전파, KL, HBM, NVLink, RAG...)" value="${esc(search)}" oninput="search=this.value;render();" />
        <div class="grid">
          ${SECTORS.map(s => {
            const cnt = DATA.topics.filter(t => t.domain_code === s.id).length;
            return `<button class="tile ${sector===s.id && !q ? 'active':''}" onclick="sector='${s.id}';search='';render();">
              <div style="font-weight:800;font-size:14px;">${s.label}</div>
              <div class="meta" style="margin-top:4px;">${cnt}개 토픽</div>
            </button>`;
          }).join("")}
        </div>
        <div class="list">
          ${filtered.map(t => `<button class="row" onclick="activeSlug='${t.slug}';activeLv=1;render();">
            <span style="display:flex;align-items:center;gap:8px;min-width:0;">
              <span class="code">${esc(t.module_code)}</span>
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(t.name_ko)}</span>
            </span><span>›</span>
          </button>`).join("")}
        </div>
        <p class="meta" style="text-align:center;">PC가 꺼져 있어도 읽을 수 있는 ADR-0005 읽기 전용 정적 미러 · 생성 시각: ${esc(DATA.generated_at)}</p>
      `;
    }

    fetch("./atlas-snapshot.json").then(r => r.json()).then(d => { DATA = d; render(); });
  </script>
</body>
</html>
"""


def build_static_mirror_snapshot(
    conn: sqlite3.Connection,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate an ADR-0005 safe static read-only mirror (ZERO personal scores/tokens/drafts)."""
    cfg = get_settings()
    out_dir = output_dir or (cfg.data_dir / "static_mirror")
    out_dir.mkdir(parents=True, exist_ok=True)

    topic_rows = conn.execute(
        """
        SELECT id, slug, name_en, name_ko, domain_code, domain_label,
               module_code, module_name, seed_wave, summary_ko, key_question_ko
        FROM tech_topics
        ORDER BY seed_wave ASC, is_flagship DESC, id ASC
        """
    ).fetchall()

    topics_payload: list[dict[str, Any]] = []
    docs_exported = 0
    for t in topic_rows:
        doc_rows = conn.execute(
            """
            SELECT sd.level, sd.title, dv.body_markdown, dv.version_num
            FROM study_documents sd
            JOIN document_versions dv ON dv.id = sd.current_version_id
            WHERE sd.topic_id = ? AND dv.approval_status = 'approved'
            ORDER BY sd.level ASC
            """,
            (t["id"],),
        ).fetchall()
        docs = [dict(d) for d in doc_rows]
        docs_exported += len(docs)
        topics_payload.append(
            {
                "slug": t["slug"],
                "name_en": t["name_en"],
                "name_ko": t["name_ko"],
                "domain_code": t["domain_code"],
                "domain_label": t["domain_label"],
                "module_code": t["module_code"],
                "module_name": t["module_name"],
                "summary_ko": t["summary_ko"],
                "key_question_ko": t["key_question_ko"],
                "documents": docs,
            }
        )

    briefing = generate_daily_briefing(conn, minutes=10)
    snapshot = {
        "schema_version": "atlas-static-mirror-v1",
        "adr_0005_personal_data_stripped": True,
        "generated_at": utc_now_iso(),
        "stats": {
            "topics_count": len(topics_payload),
            "documents_count": docs_exported,
            "frontier_models_count": len(FRONTIER_MODEL_REPORTS),
        },
        "daily_briefing": {
            "title": briefing.get("title", ""),
            "body_markdown": briefing.get("body_markdown", ""),
        },
        "frontier_models": FRONTIER_MODEL_REPORTS,
        "topics": topics_payload,
    }

    json_path = out_dir / "atlas-snapshot.json"
    html_path = out_dir / "index.html"
    json_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(STATIC_MIRROR_HTML, encoding="utf-8")

    return {
        "status": "exported",
        "output_dir": str(out_dir),
        "index_html": str(html_path),
        "snapshot_json": str(json_path),
        "topics_count": len(topics_payload),
        "documents_count": docs_exported,
        "personal_data_included": False,
    }


def main() -> None:
    with db_session() as conn:
        result = build_static_mirror_snapshot(conn)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
