import { describe, expect, it } from 'vitest';
import { Clock } from './format';
import { stayTitle } from './stayReport';

const clock = new Clock('UTC');
const now = new Date('2026-12-22T18:00:00Z');

describe('a past stay', () => {
  it('is called by who stayed and the days', () => {
    const stay = { starts_at: '2026-12-11T21:00:00Z', ends_at: '2026-12-13T15:00:00Z' };
    expect(stayTitle({ state: 'guests', ...stay }, clock, now)).toBe(
      'Guests, Fri, Dec 11 to Sun, Dec 13'
    );
  });

  it('names one day once', () => {
    const stay = { starts_at: '2026-12-11T10:00:00Z', ends_at: '2026-12-11T15:00:00Z' };
    expect(stayTitle({ state: 'owner', ...stay }, clock, now)).toBe('Owner, Fri, Dec 11');
  });
});
