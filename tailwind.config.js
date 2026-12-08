/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: ['class'],
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['var(--font-sans)'],
        mono: ['var(--font-mono)'],
      },
      colors: {
        border: 'oklch(var(--border))',
        'border-strong': 'oklch(var(--border-strong))',
        input: 'oklch(var(--input))',
        ring: 'oklch(var(--ring))',
        background: 'oklch(var(--background))',
        foreground: 'oklch(var(--foreground))',
        primary: { DEFAULT: 'oklch(var(--primary))', foreground: 'oklch(var(--primary-foreground))' },
        secondary: { DEFAULT: 'oklch(var(--secondary))', foreground: 'oklch(var(--secondary-foreground))' },
        destructive: { DEFAULT: 'oklch(var(--destructive))', foreground: 'oklch(var(--destructive-foreground))' },
        muted: { DEFAULT: 'oklch(var(--muted))', foreground: 'oklch(var(--muted-foreground))' },
        accent: { DEFAULT: 'oklch(var(--accent))', foreground: 'oklch(var(--accent-foreground))' },
        popover: { DEFAULT: 'oklch(var(--popover))', foreground: 'oklch(var(--popover-foreground))' },
        card: { DEFAULT: 'oklch(var(--card))', foreground: 'oklch(var(--card-foreground))' },
        surface: { DEFAULT: 'oklch(var(--surface))', hover: 'oklch(var(--surface-hover))' },
        code: { DEFAULT: 'oklch(var(--code))', border: 'oklch(var(--code-border))', muted: 'oklch(var(--code-muted))', hover: 'oklch(var(--code-hover))' },
        success: 'oklch(var(--success))',
        overlay: 'oklch(var(--overlay))',
        note: {
          blue: { DEFAULT: 'oklch(var(--note-blue))', bg: 'oklch(var(--note-blue-bg))' },
          amber: { DEFAULT: 'oklch(var(--note-amber))', bg: 'oklch(var(--note-amber-bg))' },
          green: { DEFAULT: 'oklch(var(--note-green))', bg: 'oklch(var(--note-green-bg))' },
        },
      },
      borderRadius: {
        xl: 'calc(var(--radius) + 4px)',
        lg: 'var(--radius)',
        md: 'calc(var(--radius) - 2px)',
        sm: 'calc(var(--radius) - 4px)',
      },
      boxShadow: {
        code: 'var(--shadow-code)',
        modal: 'var(--shadow-modal)',
      },
    },
  },
  plugins: [require('tailwindcss-animate')],
}
