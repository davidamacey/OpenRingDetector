/** How the known vehicles and people are told about. */
import type { Subject, Visit } from './api/client';
import { money, type Clock } from './format';

/** What happens when it arrives on a new clip, as the owner set it. */
export function onArrival(s: Subject): string {
  return s.notify_arrival ? 'A visit starts and you are told' : 'A visit starts, no message';
}

/** What happens when it leaves, with the reminder to pay if there is one. */
export function onDeparture(s: Subject): string {
  const ends = s.notify_departure
    ? 'The visit ends and you are told'
    : 'The visit ends, no message';
  if (!s.pay_on_departure) return ends;
  return `${ends}, then a reminder to pay${s.pay_amount ? ` ${money(s.pay_amount)}` : ''}`;
}

/** "Arrived Mon, Mar 2, 3:00 PM, left 5:30 PM" */
export function stay(visit: Visit, clock: Clock, now = new Date()): string {
  const arrived = `Arrived ${clock.when(visit.arrived_at, now)}`;
  if (!visit.departed_at) return `${arrived}, still here`;
  return `${arrived}, left ${clock.until(visit.arrived_at, visit.departed_at, now)}`;
}
