/**
 * The UI's style rules, enforced over the source: token classes only (no palette colours, colour
 * literals or pixel text sizes), the app's type scale, no `uppercase`, and no emoji or glyph icons.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const SRC = fileURLToPath(new URL('..', import.meta.url));
const FILES = readdirSync(SRC, { recursive: true, encoding: 'utf-8' })
  // The generated API types are not written by hand.
  .filter((f) => /\.(svelte|ts)$/.test(f) && !f.endsWith('.test.ts') && !f.endsWith('api/types.ts'))
  .map((f) => ({
    file: f,
    code: readFileSync(`${SRC}/${f}`, 'utf-8')
      .replace(/<!--[\s\S]*?-->/g, '')
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/(^|\s)\/\/.*$/gm, '$1'),
  }));

const RULES: [string, RegExp][] = [
  [
    'palette colour',
    /(?<![\w-])(?:bg|text|border|ring|fill|stroke|from|to|accent)-(?:zinc|slate|gray|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|pink|rose)-\d{2,3}/,
  ],
  [
    'hard-coded colour (use a token from app.css)',
    /(?<!&)#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch)\(|(?<![\w-])(?:bg|text|border|ring|fill|stroke|from|to|accent|shadow|outline)-(?:white|black)\b/,
  ],
  ['arbitrary text size', /\btext-\[[\d.]+(px|rem|em)\]/],
  ['Tailwind size scale', /\btext-(xs|sm|base|lg|xl|[2-9]xl)\b/],
  ['uppercase', /(?<=class="[^"]*)\buppercase\b/],
  // A match is "sure", "likely" or "maybe" (`likelihood`), not a number.
  [
    'confidence as a percentage',
    /\* 100\)\}% alike|(title|note)="\{Math\.round\([^"]*% (sure|alike)/,
  ],
  ['emoji or glyph icon', /[\p{Extended_Pictographic}←-⇿⌀-➿⬀-⯿‹›«»]/u],
];

describe('design rules', () => {
  it('scans the source', () => {
    expect(FILES.length).toBeGreaterThan(20);
  });

  it.each(RULES)('has no %s', (_, pattern) => {
    expect(FILES.filter((f) => pattern.test(f.code)).map((f) => f.file)).toEqual([]);
  });
});
