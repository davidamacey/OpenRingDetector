/** The people of the house: what each may do and where their alerts go. */
import type { AlertKind, Person, PersonEdit } from '#lib/api/client.js';

export const KINDS: { kind: AlertKind; label: string }[] = [
  { kind: 'arrival', label: 'Arrivals' },
  { kind: 'departure', label: 'Departures' },
  { kind: 'payment', label: 'Payments to make' },
  { kind: 'ding', label: 'Doorbell' },
  { kind: 'incident', label: 'Accidents and damage' },
  { kind: 'object', label: 'Animals and things' },
  { kind: 'scene', label: 'How it looks, such as snow' },
  { kind: 'trouble', label: 'Problems with the system' },
  { kind: 'digest', label: 'Daily digest' },
  { kind: 'stay', label: 'End-of-stay report' },
];

export function blank(): Required<PersonEdit> {
  return { name: '', role: 'viewer', kinds: [], ntfy_topic: '', email: '' };
}

export function toEdit({ name, role, kinds, ntfy_topic, email }: Required<PersonEdit>) {
  return { name, role, kinds: [...kinds], ntfy_topic, email };
}

/** The chosen kinds with this one added or taken away, in the order they are offered. */
export function toggled(chosen: AlertKind[], kind: AlertKind, on: boolean): AlertKind[] {
  return KINDS.map((k) => k.kind).filter((k) => (k === kind ? on : chosen.includes(k)));
}

/** Anyone who knows a topic can read it, so it is 128 random bits. */
export function randomTopic(): string {
  // getRandomValues, not randomUUID: it also works over plain HTTP on the home network.
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return `ring-${Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')}`;
}

export function routeText(person: Person): string {
  if (!person.kinds.length) return 'No alerts';
  const what = KINDS.filter((k) => person.kinds.includes(k.kind)).map((k) => k.label);
  const where = [person.ntfy_topic && `ntfy topic ${person.ntfy_topic}`, person.email];
  const to = where.filter(Boolean).join(' and ');
  return to ? `${what.join(', ')}: ${to}` : 'Chosen, but no topic or email to send to';
}
