/**
 * Node, but with modules built for the browser, so Svelte compiles runes for the client and
 * effects run in rune tests.
 * https://vitest.dev/guide/environment#custom-environment
 */
import type { Environment } from 'vitest/runtime';

export default {
  name: 'client',
  viteEnvironment: 'client',
  setup: () => ({ teardown() {} }),
} satisfies Environment;
