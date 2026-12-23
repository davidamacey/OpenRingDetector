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
