// https://svelte.dev/docs/kit/types#app.d.ts
declare global {
  type ThemeChoice = 'system' | 'light' | 'dark';

  interface Window {
    /** Set by `static/theme.js`. */
    theme: { read(): ThemeChoice; choose(choice: ThemeChoice): void };
  }
}

export {};
