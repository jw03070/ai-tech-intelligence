import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        // 60/30 Midnight Navy Editorial Surface Scale (Zero pitch-black)
        zinc: {
          50: "#f8fafc",
          100: "#f1f5f9",
          200: "#e2e8f0",
          300: "#cbd5e1",
          400: "#97a8c2",
          500: "#6a7f9e",
          600: "#475a78",
          700: "#2b3f61",
          800: "#1f3252",
          900: "#13223b",
          950: "#0c1628",
        },
        // 10% Sharp Complementary Accent: Warm Observatory Amber-Gold (high chromatic contrast on Navy!)
        emerald: {
          50: "#fffbeb",
          100: "#fef3c7",
          200: "#fde68a",
          300: "#fcd34d",
          400: "#fbbf24",
          500: "#f5a524",
          600: "#d97706",
          700: "#b45309",
          800: "#92400e",
          900: "#78350f",
          950: "#451a03",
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
