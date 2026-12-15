/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        bg: '#07080A',
        surface: 'rgba(14, 17, 22, 0.86)',
        'surface-hover': 'rgba(20, 24, 31, 0.90)',
        'surface-subtle': 'rgba(14, 17, 22, 0.85)',
        'surface-code': 'rgba(9, 11, 15, 0.94)',
        'surface-input': '#1A2029',
        hairline: 'rgba(255, 255, 255, 0.14)',
        'hairline-strong': 'rgba(255, 255, 255, 0.24)',
        'input-border': 'rgba(255, 255, 255, 0.28)',
        ink: '#F4F7FB',
        muted: '#C2CAD6',
        placeholder: '#B2BBC8',
        accent: '#9CC9E8',
        success: '#6FCF97',
        error: '#EB7A77',
        titanium: {
          950: '#07080A',
          900: '#0C0E12',
          850: '#12151A',
          800: '#181C23',
          700: '#242A34',
          600: '#353D4B',
          400: '#C2CAD6',
          200: '#DAE0EA',
          100: '#F4F7FB',
        },
      },
      borderRadius: {
        glass: '16px',
      },
      boxShadow: {
        glass:
          '0 24px 64px -16px rgba(0, 0, 0, 0.75), inset 0 1px 0 0 rgba(255, 255, 255, 0.10)',
        'glass-hover':
          '0 28px 72px -16px rgba(0, 0, 0, 0.85), inset 0 1px 0 0 rgba(255, 255, 255, 0.16)',
        'code-inset':
          'inset 0 2px 6px 0 rgba(0, 0, 0, 0.65), inset 0 1px 0 0 rgba(255, 255, 255, 0.06)',
      },
      fontFamily: {
        sans: ['"Geist Variable"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"Geist Mono Variable"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      transitionTimingFunction: {
        titanium: 'cubic-bezier(0.22, 1, 0.36, 1)',
      },
    },
  },
  plugins: [],
}
