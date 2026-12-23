/**
 * The geometry of a day at the house: where a time sits on a bar, which marks merge, where the
 * hour marks go, and the scale of the clips-per-day chart. Times are instants (UTC with an
 * offset); the day's start and end come from the house clock, so a 23 or 25 hour day is drawn
 * as it was lived.
 */
import type { Category } from './api/client';

/**
 * Marks closer than this many pixels become one mark with a count. On touch the targets are
 * 44 px wide, so marks merge at that distance there or one would cover the next.
 */
export const MERGE_PX = 6;
export const MERGE_TOUCH_PX = 44;

/** Series colours by slot (`--color-series-N`), and the two that are not series. */
export type Tone = 'series-1' | 'series-2' | 'series-3' | 'series-4' | 'danger' | 'muted';

export type LaneKey = 'known' | 'person' | 'vehicle' | 'wildlife' | 'incident' | 'motion';

/** Top to bottom. Identity is the lane's place and label; the colour only repeats it. */
export const LANES: { key: LaneKey; label: string; tone: Tone }[] = [
  { key: 'known', label: 'Known', tone: 'series-3' },
  { key: 'person', label: 'People', tone: 'series-1' },
  { key: 'vehicle', label: 'Vehicle', tone: 'series-2' },
  { key: 'wildlife', label: 'Wildlife', tone: 'series-4' },
  { key: 'incident', label: 'To check', tone: 'danger' },
  { key: 'motion', label: 'Motion', tone: 'muted' },
];

/** A lane of the day bar; `key` is what marks and bands name in their `lane`. */
export interface StripLane {
  key: string;
  label: string;
  tone: Tone;
}

/** One clip on the day bar. */
export interface StripMark {
  uuid: string;
  at: string;
  lane: string;
  tone: Tone;
  /** What it was, for the tooltip and screen readers: "Bear", "Housekeeper". */
  headline: string;
  poster: boolean;
  href: string;
}

/** A stretch of time on the day bar, such as a visit; `to` null is still going on. */
export interface StripBand {
  uuid: string;
  from: string;
  to: string | null;
  lane: string;
  label: string;
  href: string;
}

/** Which tone a merged mark wears: the most pressing of its marks. */
const PRESSING: Tone[] = ['danger', 'series-4', 'series-3', 'series-1', 'series-2', 'muted'];

export function leadTone(marks: { tone: Tone }[]): Tone {
  return PRESSING.find((t) => marks.some((m) => m.tone === t)) ?? 'muted';
}

export function laneOf(category: Category): LaneKey {
  return category === 'animal' || category === 'quiet' ? 'motion' : category;
}

export function toneOf(category: Category): Tone {
  const key = laneOf(category);
  return LANES.find((l) => l.key === key)!.tone;
}

/** The day `n` days from `key` (2026-12-31 + 1 is 2027-01-01). */
export function shiftDay(key: string, n: number): string {
  const at = new Date(`${key}T00:00:00Z`);
  at.setUTCDate(at.getUTCDate() + n);
  return at.toISOString().slice(0, 10);
}

/** A house day as two instants; `endOfDay` is the house clock's. */
export function bounds(key: string, endOfDay: (key: string) => string) {
  return { start: endOfDay(shiftDay(key, -1)), end: endOfDay(key) };
}

/** Where `at` falls between `start` and `end`, from 0 to 1. */
export function fraction(at: string | Date, start: string, end: string): number {
  const s = Date.parse(start);
  const f = (new Date(at).getTime() - s) / (Date.parse(end) - s);
  return Math.min(1, Math.max(0, f));
}

/** "3:15 PM" from the house clock, as a 24 hour hour and minute. */
export function clockHour(label: string): { hour: number; minute: number } {
  const m = /^(\d{1,2}):(\d{2})\s?(AM|PM)$/.exec(label.replace(/\u202f/g, ' ').trim());
  if (!m) return { hour: -1, minute: -1 };
  return { hour: (Number(m[1]) % 12) + (m[3] === 'PM' ? 12 : 0), minute: Number(m[2]) };
}

export function tickLabel(hour: number): string {
  if (hour === 0) return '12 AM';
  if (hour === 12) return '12 PM';
  return String(hour % 12);
}

/**
 * The whole hours of the house clock that are a multiple of `every`, as a share of the bar.
 * Walks in quarter hours so that zones half an hour off UTC still land on the hour.
 */
export function hourTicks(
  start: string,
  end: string,
  every: number,
  time: (at: Date) => string
): { at: number; hour: number }[] {
  const s = Date.parse(start);
  const e = Date.parse(end);
  const out: { at: number; hour: number }[] = [];
  for (let t = s; t <= e; t += 15 * 60_000) {
    const { hour, minute } = clockHour(time(new Date(t)));
    if (minute === 0 && hour % every === 0) out.push({ at: (t - s) / (e - s), hour });
  }
  return out;
}

export interface Group<M> {
  /** Pixels from the left edge: the middle of the first and last mark. */
  x: number;
  marks: M[];
}

/** Marks in time order, those closer than `gap` px to the one before merged into one group. */
export function groupMarks<M extends { at: string | Date }>(
  marks: M[],
  start: string,
  end: string,
  width: number,
  gap = MERGE_PX
): Group<M>[] {
  const placed = marks
    .map((m) => ({ m, x: fraction(m.at, start, end) * width }))
    .sort((a, b) => a.x - b.x);
  const out: (Group<M> & { first: number; last: number })[] = [];
  for (const { m, x } of placed) {
    const g = out.at(-1);
    if (g && x - g.last < gap) {
      g.marks.push(m);
      g.last = x;
      g.x = (g.first + x) / 2;
    } else out.push({ x, marks: [m], first: x, last: x });
  }
  return out.map(({ x, marks }) => ({ x, marks }));
}

/** The mark a key moves to among `n`, or null when the key is not one of ours. */
export function step(at: number, n: number, key: string): number | null {
  if (!n) return null;
  const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: n - 1 }[key];
  return to === undefined ? null : Math.min(n - 1, Math.max(0, to));
}

/** Ticks 1, 2 or 5 times a power of ten apart, about four of them, up to a top of at least 4. */
export function niceScale(value: number): { max: number; ticks: number[] } {
  const top = Math.max(4, value);
  const raw = top / 4;
  const power = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 5, 10].map((m) => m * power).find((u) => u >= raw)!;
  const max = Math.ceil(top / unit) * unit;
  return { max, ticks: Array.from({ length: max / unit + 1 }, (_, i) => i * unit) };
}

/** The segments of one stacked bar, bottom up, in `order`; empty kinds left out. */
export function stack(
  counts: Partial<Record<string, number>>,
  order: readonly string[]
): { key: string; y0: number; y1: number }[] {
  let y = 0;
  const out = [];
  for (const key of order) {
    const n = counts[key] ?? 0;
    if (n > 0) out.push({ key, y0: y, y1: (y += n) });
  }
  return out;
}
