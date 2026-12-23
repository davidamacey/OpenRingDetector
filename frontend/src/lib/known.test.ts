import { describe, expect, it } from 'vitest';
import type { Subject, Visit } from './api/client';
import { Clock } from './format';
import { onArrival, onDeparture, stay } from './known';

const visit = (over: Partial<Visit>) =>
  ({
    uuid: 'v',
    arrived_at: '2026-03-02T15:00:00Z',
    departed_at: null,
    ...over,
  }) as Visit;
const clock = new Clock('UTC');
const now = new Date('2026-03-10T12:00:00Z');

describe('a visit', () => {
  it('says when it began and whether it is over', () => {
    expect(stay(visit({}), clock, now)).toBe('Arrived Mon, Mar 2, 3:00 PM, still here');
    expect(stay(visit({ departed_at: '2026-03-02T17:30:00Z' }), clock, now)).toBe(
      'Arrived Mon, Mar 2, 3:00 PM, left 5:30 PM'
    );
  });
});

describe('what a subject does', () => {
  it('reads as the owner set it', () => {
    const s = {
      notify_arrival: false,
      notify_departure: true,
      pay_on_departure: true,
      pay_amount: '80.00',
    } as Subject;
    expect(onArrival(s)).toBe('A visit starts, no message');
    expect(onDeparture(s)).toBe('The visit ends and you are told, then a reminder to pay $80.00');
    expect(onDeparture({ ...s, pay_on_departure: false })).toBe('The visit ends and you are told');
  });
});
