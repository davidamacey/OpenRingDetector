/** How the known vehicles and people are told about, on their own page and on a clip. */
import type { Detection, Subject, Visit } from './api/client';
import { money, type Clock } from './format';

/** What happens when it comes and goes, in one line. */
export function rulesLine(s: Subject): string {
  const told = [s.notify_arrival && 'arrival', s.notify_departure && 'departure'].filter(Boolean);
  const line = told.length
    ? `Tells you on ${told.join(' and ')}`
    : 'Keeps its visits without telling you';
  if (!s.pay_on_departure) return line;
  return `${line}; reminds you to pay${s.pay_amount ? ` ${money(s.pay_amount)}` : ''}`;
}

const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const percent = (score: number) => `${Math.round(score * 100)}% match`;

/** "Housekeeper, Red Alfa Romeo Stelvio, 94% match" */
export function statement(d: Detection, subject?: Pick<Subject, 'description'>): string {
  return [d.subject, subject?.description, d.subject_score !== null && percent(d.subject_score)]
    .filter(Boolean)
    .join(', ');
}

/** A recognised box is stated; only an unnamed car or person is asked about. */
export function panelFor(d: Detection): 'known' | 'name' | 'other' {
  if (d.subject_uuid) return 'known';
  return d.teachable ? 'name' : 'other';
}

/** The cars and people in a picture that nobody has named. */
export function toName(detections: Detection[]): Detection[] {
  return detections.filter((d) => d.teachable && !d.subject_uuid);
}

/** Each known subject in the clip once, by the box it is surest of in a picture still stored. */
export function recognised(frames: { available: boolean; detections: Detection[] }[]): Detection[] {
  const best = new Map<string, [boolean, Detection]>();
  for (const f of frames)
    for (const d of f.detections) {
      if (!d.subject_uuid) continue;
      const had = best.get(d.subject_uuid);
      const better =
        !had ||
        (f.available && !had[0]) ||
        (f.available === had[0] && (d.subject_score ?? 0) > (had[1].subject_score ?? 0));
      if (better) best.set(d.subject_uuid, [f.available, d]);
    }
  return [...best.values()].map(([, d]) => d);
}

/** What a screen reader says for one box on the picture. */
export function boxLabel(d: Detection): string {
  if (d.subject)
    return [d.subject, d.label, d.subject_score !== null && percent(d.subject_score)]
      .filter(Boolean)
      .join(', ');
  return d.teachable ? `${capital(d.label)}, not named yet` : capital(d.label);
}

/** "Arrived Mon, Mar 2, 3:00 PM, left 5:30 PM" */
export function stay(visit: Visit, clock: Clock, now = new Date()): string {
  const arrived = `Arrived ${clock.when(visit.arrived_at, now)}`;
  if (!visit.departed_at) return `${arrived}, still here`;
  return `${arrived}, left ${clock.until(visit.arrived_at, visit.departed_at, now)}`;
}

const PAGES: [RegExp, string][] = [
  [/^\/timeline/, 'Timeline'],
  [/^\/activity/, 'Activity'],
  [/^\/visits\/[^/]+$/, 'Visit'],
  [/^\/visits/, 'Visits'],
  [/^\/known\/?$/, 'Known'],
  [/^\/alerts/, 'Alerts'],
  [/^\/$/, 'Overview'],
];

/** Where Back goes, named after the page the viewer came from; `home` when there was none. */
export function backTo(
  from: string | undefined,
  names: Record<string, string>,
  home = { href: '/timeline', label: 'Timeline' }
): { href: string; label: string } {
  if (!from) return home;
  const path = from.split('?')[0];
  const subject = /^\/known\/([^/]+)$/.exec(path)?.[1];
  const label =
    (subject && names[subject]) ?? PAGES.find(([page]) => page.test(path))?.[1] ?? 'Back';
  return { href: from, label };
}
