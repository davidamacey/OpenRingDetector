import type { CabinEvent, Category } from './api/client';
import type { IconName } from './components/ui/iconRegistry';
import { things } from './format';

export const CATEGORY: Record<Category, { label: string; icon: IconName; chip: string }> = {
  incident: { label: 'To check', icon: 'triangle-alert', chip: 'chip-danger' },
  wildlife: { label: 'Wildlife', icon: 'paw-print', chip: 'chip-warn' },
  known: { label: 'Known', icon: 'star', chip: 'chip-success' },
  person: { label: 'People', icon: 'user', chip: 'chip-accent' },
  vehicle: { label: 'Vehicle', icon: 'car', chip: '' },
  animal: { label: 'Pet or bird', icon: 'paw-print', chip: '' },
  quiet: { label: 'Nothing new', icon: 'minus', chip: '' },
};

export const FILTERS: { value: string; label: string }[] = [
  { value: '', label: 'All' },
  ...(['incident', 'wildlife', 'known', 'person', 'vehicle'] as const).map((value) => ({
    value,
    label: CATEGORY[value].label,
  })),
];

/** An event with nothing in it but an alert, such as snow, is not "nothing new". */
export function badge(e: CabinEvent): { label: string; icon: IconName; chip: string } {
  if (e.category === 'quiet' && e.alerts.length)
    return { label: 'Alert', icon: 'bell', chip: 'chip-accent' };
  return CATEGORY[e.category];
}

export function accident(incident: 'possible' | 'likely'): string {
  return `${incident === 'likely' ? 'Likely' : 'Possible'} accident or damage`;
}

/** What to call an event in a list. */
export function headline(e: CabinEvent): string {
  if (e.status === 'pending') return 'Waiting for the clip';
  if (e.subjects.length) return e.subjects.join(' and ');
  if (e.kind === 'ding') return 'Doorbell';
  if (e.category === 'quiet' && e.alerts.length) return e.alerts.join(' and ');
  const seen = things(e.labels);
  if (!seen && e.incident && e.incident !== 'none') return accident(e.incident);
  if (e.category === 'quiet') return seen ? `Nothing new (${seen} parked)` : 'Motion only';
  return seen.charAt(0).toUpperCase() + seen.slice(1);
}

/** Nothing seen and no alert: the clips a reader skips. */
export function isQuiet(e: Pick<CabinEvent, 'category' | 'alerts'>): boolean {
  return e.category === 'quiet' && !e.alerts.length;
}

export type Row<E> = { kind: 'clip'; event: E } | { kind: 'quiet'; events: E[] };

/** A list of clips with each run of two or more `quiet` ones folded into one row. */
export function foldQuiet<E>(items: E[], quiet: (item: E) => boolean): Row<E>[] {
  const rows: Row<E>[] = [];
  let run: E[] = [];
  const flush = () => {
    if (run.length > 1) rows.push({ kind: 'quiet', events: run });
    else if (run.length) rows.push({ kind: 'clip', event: run[0] });
    run = [];
  };
  for (const item of items) {
    if (quiet(item)) run.push(item);
    else {
      flush();
      rows.push({ kind: 'clip', event: item });
    }
  }
  flush();
  return rows;
}

export function quietRun(n: number, from: string, to: string): string {
  return `${n} clips with nothing new, ${from} to ${to}`;
}

/** Activity for a house day, `2026-12-22`. */
export function dayHref(key: string): string {
  return `/activity?day=${key}`;
}
