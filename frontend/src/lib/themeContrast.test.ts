/**
 * Both palettes in `app.css` against WCAG 2.2: 4.5:1 for text (1.4.3), 3:1 for marks and the
 * outlines of controls (1.4.11).
 * https://www.w3.org/TR/WCAG22/#contrast-minimum
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const CSS = readFileSync(fileURLToPath(new URL('../app.css', import.meta.url)), 'utf-8');
const COLOR = /rgb\([^)]*\)|#[0-9a-f]{6}\b|\bwhite\b|\bblack\b/g;

type Rgba = [number, number, number, number];
type Theme = 'light' | 'dark';

function parse(text: string): Rgba {
  if (text === 'white') return [255, 255, 255, 1];
  if (text === 'black') return [0, 0, 0, 1];
  if (text.startsWith('#'))
    return [...[1, 3, 5].map((i) => parseInt(text.slice(i, i + 2), 16)), 1] as Rgba;
  const [r, g, b, a = 1] = text.match(/[\d.]+/g)!.map(Number);
  return [r, g, b, a];
}

/** Each colour token as written: one colour, or `light-dark(light, dark)`. */
const TOKENS = new Map(
  [...CSS.matchAll(/--color-([a-z0-9-]+):\s*([^;]+);/g)].map(([, name, value]) => [
    name,
    value.match(COLOR)!,
  ])
);

function token(name: string, theme: Theme): Rgba {
  const values = TOKENS.get(name);
  if (!values) throw new Error(`no token --color-${name}`);
  return parse(values[theme === 'dark' ? values.length - 1 : 0]);
}

const over = ([r, g, b, a]: Rgba, [R, G, B]: Rgba): Rgba => [
  r * a + R * (1 - a),
  g * a + G * (1 - a),
  b * a + B * (1 - a),
  1,
];

function luminance([r, g, b]: Rgba): number {
  const [R, G, B] = [r, g, b].map((v) => {
    const c = v / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * R + 0.7152 * G + 0.0722 * B;
}

function ratio(a: Rgba, b: Rgba): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

const SURFACES = ['surface-0', 'surface-1', 'surface-2', 'surface-3'];
const SERIES = ['series-1', 'series-2', 'series-3', 'series-4'];
const TINTS = ['accent', 'success', 'warn', 'danger'];
/** Drawn over pictures, so the same whatever the theme. */
const FIXED = ['scrim', 'on-scrim', 'scrim-warn'];

type Pair = [fg: string, bg: string[], min: number];
/** Foreground, its backgrounds from the top down (the last is opaque), and the least ratio. */
const PAIRS: Pair[] = [
  ...['fg-1', 'fg-2', 'fg-3'].flatMap((fg) => SURFACES.map((s): Pair => [fg, [s], 4.5])),
  ...TINTS.flatMap((t) =>
    ['surface-0', 'surface-1', 'surface-2'].map((s): Pair => [`${t}-text`, [`${t}-soft`, s], 4.5])
  ),
  ...['success', 'warn', 'danger'].flatMap((c) =>
    ['surface-0', 'surface-1'].map((s): Pair => [c, [s], 4.5])
  ),
  ['on-fill', ['accent-fill'], 4.5],
  ['on-fill', ['danger-fill'], 4.5],
  ...['surface-0', 'surface-1', 'surface-2'].map((s): Pair => ['field-line', [s], 3]),
  ...['surface-0', 'surface-1'].map((s): Pair => ['accent', [s], 3]),
  ...SERIES.map((c): Pair => [c, ['surface-1'], 3]),
  // The counts on the day strip.
  ...[...SERIES, 'danger', 'fg-3'].map((c): Pair => ['surface-0', [c], 4.5]),
  ['knob', ['accent-fill'], 3],
  ['knob', ['track-off'], 3],
];

describe.each(['light', 'dark'] as const)('the %s palette', (theme) => {
  it.each(PAIRS)('reads %s on %s at %d:1', (fg, layers, min) => {
    const bg = layers
      .map((name) => token(name, theme))
      .reduceRight((under, top) => over(top, under));
    expect(ratio(over(token(fg, theme), bg), bg)).toBeGreaterThanOrEqual(min);
  });

  it('reads on a scrim over a white picture', () => {
    const [r, g, b] = token('scrim', theme);
    const bg = over([r, g, b, 0.6], [255, 255, 255, 1]);
    expect(ratio(token('on-scrim', theme), bg)).toBeGreaterThanOrEqual(4.5);
    expect(ratio(token('scrim-warn', theme), bg)).toBeGreaterThanOrEqual(3);
  });
});

describe('the palettes', () => {
  it('gives every colour a value for each theme, but for those over pictures', () => {
    // A token with one value would keep its dark colour in the light theme.
    const single = [...TOKENS].filter(([, v]) => v.length === 1).map(([name]) => name);
    expect(single.sort()).toEqual(
      [...FIXED, 'accent-fill', 'danger-fill', 'knob', 'on-fill'].sort()
    );
  });

  it('follows the device, and a choice overrides it', () => {
    expect(CSS).toMatch(/:root \{[^}]*color-scheme: light dark;/);
    expect(CSS).toMatch(/:root\[data-theme='light'\] \{\s*color-scheme: light;/);
    expect(CSS).toMatch(/:root\[data-theme='dark'\] \{\s*color-scheme: dark;/);
  });
});
