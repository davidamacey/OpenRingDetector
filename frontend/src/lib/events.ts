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

/** What to call an event in a list. */
export function headline(e: CabinEvent): string {
  if (e.status === 'pending') return 'Waiting for the clip';
  if (e.subjects.length) return e.subjects.join(' and ');
  if (e.kind === 'ding') return 'Doorbell';
  const seen = things(e.labels);
  if (e.category === 'quiet') return seen ? `Nothing new (${seen} parked)` : 'Motion only';
  return seen.charAt(0).toUpperCase() + seen.slice(1);
}
