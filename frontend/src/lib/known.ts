/** How the known vehicles and people are told about, on their own page and on a clip. */
import type { Detection, Subject } from './api/client';
import { money } from './format';

/** What happens when it comes and goes, in one line. */
export function rulesLine(s: Subject): string {
  const told = [s.notify_arrival && 'arrival', s.notify_departure && 'departure'].filter(Boolean);
  const line = told.length
    ? `Tells you on ${told.join(' and ')}`
    : 'Keeps its visits without telling you';
  if (!s.pay_on_departure) return line;
  return `${line}; reminds you to pay${s.pay_amount ? ` ${money(s.pay_amount)}` : ''}`;
}

/** What the review queue asks about one crop. */
export function reviewQuestion(subject: string): string {
  return `Is this ${subject}?`;
}

const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/**
 * One word for how sure the monitor is, never a number. From 0.6, the default `VEHICLE_SURE`, it
 * is at least "Likely"; a match under it is the kind the Known page asks about.
 */
export function likelihood(score: number): string {
  if (score >= 0.8) return 'Sure';
  return score >= 0.6 ? 'Likely' : 'Maybe';
}

/** "Housekeeper, Red SUV" */
export function statement(d: Detection, subject?: Pick<Subject, 'description'>): string {
  return [d.subject, subject?.description].filter(Boolean).join(', ');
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
    return [
      d.subject,
      d.label,
      d.subject_score !== null && likelihood(d.subject_score).toLowerCase(),
    ]
      .filter(Boolean)
      .join(', ');
  return d.teachable ? `${capital(d.label)}, not named yet` : capital(d.label);
}

/**
 * The unnamed cars and people of a picture, each with a label that tells it from the others of
 * its kind by their order from the left: "Car, left", "Car, right"; past three, "Car 4".
 */
export function unnamedLabels(detections: Detection[]): { detection: Detection; label: string }[] {
  const named = toName(detections);
  const middle = (d: Detection) => d.x + d.w / 2;
  return named.map((d) => {
    const what = capital(d.label);
    const kin = named.filter((o) => o.label === d.label).sort((a, b) => middle(a) - middle(b));
    if (kin.length < 2) return { detection: d, label: what };
    const at = kin.indexOf(d);
    if (kin.length > 3) return { detection: d, label: `${what} ${at + 1}` };
    const where = at === 0 ? 'left' : at === kin.length - 1 ? 'right' : 'middle';
    return { detection: d, label: `${what}, ${where}` };
  });
}

/** Who wrote a clip's description, by kind; the model's own name means nothing to a reader. */
export function writtenBy(model: string | null): string {
  if (!model) return 'Ring';
  if (/^claude/i.test(model)) return 'Claude';
  if (/^(gpt|o\d|chatgpt)/i.test(model)) return 'OpenAI';
  return 'Local model';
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
