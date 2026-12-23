import { describe, expect, it } from 'vitest';
import { ago, bytes, Clock, money, span, things } from './format';

const house = new Clock('America/New_York');
const now = new Date('2026-01-10T15:00:00Z'); // 10:00 in New York

describe('the clock of the house', () => {
  it('names days by the date at the house, not in UTC', () => {
    expect(house.day('2026-01-10T04:30:00Z', now)).toBe('Yesterday');
    expect(house.day('2026-01-10T05:30:00Z', now)).toBe('Today');
    expect(house.day('2025-12-31T17:00:00Z', now)).toBe('Wednesday, December 31, 2025');
    expect(house.when('2026-01-10T14:33:00Z', now)).toBe('Today, 9:33 AM');
  });

  it('writes a short date, with the year only when it is another one', () => {
    expect(house.date('2026-01-07T15:00:00Z', now)).toBe('Wed, Jan 7');
    expect(house.date('2025-12-31T17:00:00Z', now)).toBe('Wed, Dec 31, 2025');
  });

  it('gives the year of a day in another year', () => {
    expect(house.when('2025-12-31T17:00:00Z', now)).toBe('Wed, Dec 31, 2025, 12:00 PM');
  });

  it('gives the day an end falls on only when it is not the day of the start', () => {
    expect(house.until('2026-01-10T14:00:00Z', '2026-01-10T16:30:00Z', now)).toBe('11:30 AM');
    expect(house.until('2026-01-08T14:00:00Z', '2026-01-09T16:30:00Z', now)).toBe(
      'Yesterday, 11:30 AM'
    );
  });

  it('ends a day at midnight there, across a daylight saving change', () => {
    expect(house.endOfDay('2026-01-10')).toBe('2026-01-11T05:00:00.000Z');
    expect(house.endOfDay('2026-03-08')).toBe('2026-03-09T04:00:00.000Z');
    expect(new Clock('Pacific/Auckland').endOfDay('2026-01-10')).toBe('2026-01-10T11:00:00.000Z');
  });
});

it('writes amounts people read', () => {
  expect(span(134)).toBe('2 h 14 min');
  expect(span(0)).toBe('under a minute');
  expect(span(120)).toBe('2 h');
  expect(money('150.00')).toBe('$150.00');
  expect(money(null)).toBe('');
  expect(bytes(22e6)).toBe('22 MB');
  expect(ago('2026-01-10T12:00:00Z', now)).toBe('3 h ago');
  expect(things({ car: 1, person: 2 })).toBe('2 people, 1 car');
});
