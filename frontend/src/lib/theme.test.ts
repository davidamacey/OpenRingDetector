/**
 * `static/theme.js` saves the reader's choice of theme and puts it on the page, before the first
 * paint too. It is a classic script, so it runs here against a stand-in page.
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const SCRIPT = readFileSync(at('../../static/theme.js'), 'utf-8');

function load(saved: Record<string, string> = {}, blocked = false) {
  const metas = ['light', 'dark'].map((scheme) => ({
    dataset: { scheme },
    media: `(prefers-color-scheme: ${scheme})`,
  }));
  const root = { dataset: {} as { theme?: string } };
  const document = { documentElement: root, querySelectorAll: () => metas };
  const refuse = () => {
    if (blocked) throw new Error('storage blocked');
  };
  const storage = {
    getItem: (k: string) => (refuse(), saved[k] ?? null),
    setItem: (k: string, v: string) => (refuse(), void (saved[k] = v)),
    removeItem: (k: string) => (refuse(), void delete saved[k]),
  };
  const window = {} as { theme: typeof globalThis.window.theme };
  new Function('window', 'document', 'localStorage', SCRIPT)(window, document, storage);
  return { theme: window.theme, root, saved, media: () => metas.map((m) => m.media) };
}

const FOLLOWS = ['(prefers-color-scheme: light)', '(prefers-color-scheme: dark)'];

describe('the theme', () => {
  it('follows the device until the reader chooses', () => {
    const page = load();
    expect(page.theme.read()).toBe('system');
    expect(page.root.dataset.theme).toBeUndefined();
    expect(page.media()).toEqual(FOLLOWS);
  });

  it.each([
    ['light', ['all', 'not all']],
    ['dark', ['not all', 'all']],
  ] as const)('puts a saved choice of %s on the page as it loads', (choice, media) => {
    const page = load({ 'ord-theme': choice });
    expect(page.theme.read()).toBe(choice);
    expect(page.root.dataset.theme).toBe(choice);
    expect(page.media()).toEqual(media);
  });

  it('keeps a new choice, and forgets it for the system one', () => {
    const page = load();
    page.theme.choose('light');
    expect(page.saved['ord-theme']).toBe('light');
    expect(page.root.dataset.theme).toBe('light');
    page.theme.choose('system');
    expect(page.saved).toEqual({});
    expect(page.root.dataset.theme).toBeUndefined();
    expect(page.media()).toEqual(FOLLOWS);
  });

  it('ignores a stored value it does not know', () => {
    const page = load({ 'ord-theme': 'sepia' });
    expect(page.theme.read()).toBe('system');
    expect(page.root.dataset.theme).toBeUndefined();
  });

  it('still changes the page when storage is blocked', () => {
    const page = load({}, true);
    expect(page.theme.read()).toBe('system');
    page.theme.choose('dark');
    expect(page.root.dataset.theme).toBe('dark');
  });

  it('is loaded by the page before the app', () => {
    const html = readFileSync(at('../app.html'), 'utf-8');
    expect(html.indexOf('/theme.js')).toBeGreaterThan(html.lastIndexOf('name="theme-color"'));
    expect(html.indexOf('/theme.js')).toBeLessThan(html.indexOf('%sveltekit.head%'));
  });
});
