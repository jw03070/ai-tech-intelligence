---
name: unslop-ui
description: 4-Pass Anti-Slop UI Audit and Refactoring Protocol for AI Tech Atlas. Eliminates generic AI-generated UI clichés (neon gradients, rainbow cards, emoji-as-icon abuse, unmotivated glassmorphism, flat monochrome accents) and enforces intentional editorial typography, 60/30/10 chromatic contrast, and crisp surface hierarchy.
---

# Unslop UI — 4-Pass Frontend Craft Protocol

Apply this 4-pass audit whenever designing or refactoring UI in `apps/web/`.

## Core Anti-Slop Rules
1. **No AI-Slop Color Clichés**: Ban pitch-black `#09090b` + neon emerald/violet washes, rainbow per-card gradients, and `bg-clip-text` gradient headings.
2. **Intentional 60 / 30 / 10 Chromatic Hierarchy**:
   - **60% Canvas**: Deep Midnight Navy (`#0c1628`)
   - **30% Elevated Surfaces**: Navy Slate (`#13223b` / `#192c4a`, crisp 1px `#213556` borders)
   - **10% Sharp Complementary Accent**: Warm Observatory Amber-Gold (`#f5a524` / `#fbbf24`) — high chromatic contrast against navy so primary CTAs, active tabs, progress bars, and selected states unmistakably pop without clutter.
   - **Semantic Status Only**: Muted teal (`#2dd4bf`) for verified/passed; muted coral (`#fb7185`) for error/failed.
3. **Zero Emoji-as-Icon Abuse**: Use consistent monochrome `lucide-react` icons instead of scattered inline emojis in buttons, tabs, and headers.
4. **Crisp Surfaces Over Glassmorphism**: Replace unmotivated `backdrop-blur` and uniform soft shadows with solid elevated surfaces and deliberate 1px border hierarchy.
5. **Direct, Zero-Hype Copy & Tabular Numerals**: Strip botsplaining subtitles and filler badges; use `tabular-nums` for counters, scores, and progress indicators.

## 4-Pass Execution Order
- **Pass 1 (Layout & Rhythm)**: Tighten max-widths, unify corner radii (`rounded-xl` cards, `rounded-lg` controls), and distinguish primary vs secondary containers instead of monotonous grids.
- **Pass 2 (Color & Contrast)**: Enforce 60/30/10 Midnight Navy + Warm Amber-Gold accent; verify WCAG AA+ contrast (`>= 4.5:1`) on every button, badge, and text surface.
- **Pass 3 (Typography & Microcopy)**: Tighten heading tracking, add `tabular-nums`, remove redundant helper lines.
- **Pass 4 (Surface & Diagrams)**: Align code blocks, tables, Mermaid diagrams, and PWA icons to the exact same palette.
