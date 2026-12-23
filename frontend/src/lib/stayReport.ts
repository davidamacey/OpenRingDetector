/** How a past stay is named. */
import type { StayReport } from './api/client';
import type { Clock } from './format';

export function stayTitle(
  stay: Pick<StayReport, 'state' | 'starts_at' | 'ends_at'>,
  clock: Clock,
  now = new Date()
): string {
  const who = stay.state === 'owner' ? 'Owner' : 'Guests';
  const first = clock.date(stay.starts_at, now);
  const last = clock.date(stay.ends_at, now);
  return first === last ? `${who}, ${first}` : `${who}, ${first} to ${last}`;
}
