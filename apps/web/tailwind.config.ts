import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        // Clean Korean Fintech Light Surface Scale + Refined Navy Dark Scale
        zinc: {
          50: "#f5f6fa",
          100: "#eef0f6",
          200: "#e5e8f0",
          300: "#d2d7e5",
          400: "#8b95a1",
          500: "#6b7684",
          600: "#4e5968",
          700: "#333d4b",
          800: "#1f2a40",
          900: "#162033",
          950: "#0e1525",
        },
        // Signature Royal Periwinkle / Indigo Accent (matching reference MoneyFlow UI)
        emerald: {
          50: "#f4f3ff",
          100: "#ebe9fe",
          200: "#d9d6fe",
          300: "#bdb4fe",
          400: "#8b7cf6",
          500: "#6355e8",
          600: "#5446d9",
          700: "#4538bd",
          800: "#382d99",
          900: "#2e267a",
          950: "#1d1752",
        },
      },
      fontFamily: {
        sans: ["Pretendard Variable", "Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
