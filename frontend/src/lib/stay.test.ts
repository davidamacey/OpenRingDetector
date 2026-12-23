import { describe, expect, it } from 'vitest';
import { Clock } from './format';
import { houseChoice, houseName, houseWhy, type House } from './stay';

const clock = new Clock('UTC');
const now = new Date('2026-12-22T18:00:00Z');
const house = (over: Partial<House>): House => ({
  state: 'empty',
  source: 'none',
  since: null,
  until: null,
  calendar: false,
  ...over,
});

describe('who has the house', () => {
  it('names the state', () => {
    expect(houseName(house({}))).toBe('Empty');
    expect(houseName(house({ state: 'guests' }))).toBe('Guests');
    expect(houseName(house({ state: 'owner' }))).toBe('Owner');
  });

  it('shows the choice made by hand, and Auto for everything else', () => {
    expect(houseChoice(house({ state: 'owner', source: 'manual' }))).toBe('owner');
    expect(houseChoice(house({ state: 'guests', source: 'car' }))).toBe('auto');
    expect(houseChoice(house({}))).toBe('auto');
  });

  it('says where the state comes from and since when', () => {
    const since = '2026-12-22T10:00:00Z';
    expect(houseWhy(house({}), clock, now)).toBe('Nothing says anyone is staying.');
    expect(houseWhy(house({ source: 'manual', since }), clock, now)).toBe(
      `Set by hand, since ${clock.when(since, now)}.`
    );
    expect(houseWhy(house({ state: 'guests', source: 'car', since }), clock, now)).toBe(
      `A car you have not named is parked, since ${clock.when(since, now)}.`
    );
  });

  it('gives the check-out of a booking', () => {
    const booked = house({ state: 'guests', source: 'ical', until: '2026-12-27T12:00:00Z' });
    expect(houseWhy(booked, clock, now)).toBe(
      `From the booking calendar, until ${clock.when('2026-12-27T12:00:00Z', now)}.`
    );
  });
});
