import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import adapter from '@sveltejs/adapter-static';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  // https://svelte.dev/docs/kit/migrating-to-sveltekit-3
  plugins: [
    tailwindcss(),
    sveltekit({
      preprocess: vitePreprocess(),
      adapter: adapter({ fallback: 'index.html' }),
    }),
  ],
  // Rune tests (*.svelte.test.ts) need Svelte's client build, where effects run.
  // https://svelte.dev/docs/svelte/testing, https://vitest.dev/guide/projects
  resolve: process.env.VITEST ? { conditions: ['browser'] } : {},
  test: {
    projects: [
      {
        extends: true,
        test: {
          name: 'unit',
          environment: 'node',
          include: ['src/**/*.test.ts'],
          exclude: ['src/**/*.svelte.test.ts'],
        },
      },
      {
        extends: true,
        test: {
          name: 'runes',
          environment: './src/lib/vitestClientEnvironment.ts',
          include: ['src/**/*.svelte.test.ts'],
        },
      },
    ],
  },
  server: { proxy: { '/api': process.env.API_URL ?? 'http://127.0.0.1:9553' } },
});
