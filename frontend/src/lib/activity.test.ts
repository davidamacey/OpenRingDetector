import { describe, expect, it } from 'vitest';
import {
  bounds,
  clockHour,
  fraction,
  groupMarks,
  hourTicks,
  laneOf,
  leadTone,
  LANES,
  MERGE_TOUCH_PX,
  niceScale,
  shiftDay,
  stack,
  step,
  tickLabel,
} from './activity';
import { Clock } from './format';

const NY = new Clock('America/New_York');

describe('a day at the house', () => {
  it('starts and ends at the house midnight', () => {
    const day = bounds('2026-12-22', (k) => NY.endOfDay(k));
    expect(day.start).toBe('2026-12-22T05:00:00.000Z');
    expect(day.end).toBe('2026-12-23T05:00:00.000Z');
  });

  it('is 23 hours long when the clocks go forward and 25 when they go back', () => {
    const hours = (key: string) => {
      const d = bounds(key, (k) => NY.endOfDay(k));
      return (Date.parse(d.end) - Date.parse(d.start)) / 3_600_000;
    };
    expect(hours('2026-03-08')).toBe(23);
    expect(hours('2026-11-01')).toBe(25);
  });

  it('places a time by its share of the real day, not of 24 hours', () => {
    const d = bounds('2026-03-08', (k) => NY.endOfDay(k));
    // Noon on the short day: 11 real hours after midnight, of 23.
    expect(fraction('2026-03-08T16:00:00Z', d.start, d.end)).toBeCloseTo(11 / 23);
    const long = bounds('2026-11-01', (k) => NY.endOfDay(k));
    expect(fraction('2026-11-01T17:00:00Z', long.start, long.end)).toBeCloseTo(13 / 25);
  });

  it('keeps a time outside the day on its edge', () => {
    expect(fraction('2026-12-21T00:00:00Z', '2026-12-22T05:00:00Z', '2026-12-23T05:00:00Z')).toBe(
      0
    );
    expect(fraction('2026-12-24T00:00:00Z', '2026-12-22T05:00:00Z', '2026-12-23T05:00:00Z')).toBe(
      1
    );
  });

  it('moves by whole days across months and years', () => {
    expect(shiftDay('2026-12-31', 1)).toBe('2027-01-01');
    expect(shiftDay('2026-03-01', -1)).toBe('2026-02-28');
  });
});

describe('hour marks on the bar', () => {
  it('reads the hour off the house clock', () => {
    expect(clockHour('12:00 AM')).toEqual({ hour: 0, minute: 0 });
    expect(clockHour('3:15 PM')).toEqual({ hour: 15, minute: 15 });
    expect(clockHour('12:30 PM')).toEqual({ hour: 12, minute: 30 });
  });

  it('labels midnight and noon in full and the rest by number', () => {
    expect([0, 3, 12, 21].map(tickLabel)).toEqual(['12 AM', '3', '12 PM', '9']);
  });

  it('has one mark every 6 hours on a normal day, ends included', () => {
    const d = bounds('2026-12-22', (k) => NY.endOfDay(k));
    const ticks = hourTicks(d.start, d.end, 6, (t) => NY.time(t));
    expect(ticks.map((t) => t.hour)).toEqual([0, 6, 12, 18, 0]);
    expect(ticks.map((t) => t.at)).toEqual([0, 0.25, 0.5, 0.75, 1]);
  });

  it('skips the hour that does not exist when the clocks go forward', () => {
    const d = bounds('2026-03-08', (k) => NY.endOfDay(k));
    const ticks = hourTicks(d.start, d.end, 1, (t) => NY.time(t));
    expect(ticks).toHaveLength(24);
    expect(ticks.map((t) => t.hour)).not.toContain(2);
  });
});

describe('marks on a lane', () => {
  const day = { start: '2026-12-22T00:00:00Z', end: '2026-12-23T00:00:00Z' };
  const at = (minutes: number) => ({ at: new Date(Date.parse(day.start) + minutes * 60_000) });

  it('merge when closer than 6 px, and keep their count', () => {
    // 1440 px wide: one pixel per minute.
    const groups = groupMarks([at(600), at(603), at(610), at(700)], day.start, day.end, 1440);
    expect(groups.map((g) => g.marks.length)).toEqual([2, 1, 1]);
    expect(groups[0].x).toBeCloseTo(601.5);
  });

  it('chain: each mark joins the group when it is close to the last one', () => {
    const groups = groupMarks([at(100), at(105), at(110), at(115)], day.start, day.end, 1440);
    expect(groups).toHaveLength(1);
    expect(groups[0].marks).toHaveLength(4);
  });

  it('come out in time order whatever order they came in', () => {
    const groups = groupMarks([at(900), at(100)], day.start, day.end, 1440);
    expect(groups.map((g) => Math.round(g.x))).toEqual([100, 900]);
  });

  it('merge sooner on touch, where a finger needs room', () => {
    expect(groupMarks([at(600), at(640)], day.start, day.end, 1440, MERGE_TOUCH_PX)).toHaveLength(
      1
    );
    expect(groupMarks([at(600), at(640)], day.start, day.end, 1440)).toHaveLength(2);
  });

  it('merge less on a wider bar', () => {
    expect(groupMarks([at(600), at(603)], day.start, day.end, 2880)).toHaveLength(2);
  });
});

describe('lanes', () => {
  it('come in a fixed order, people before cars, plain motion last', () => {
    expect(LANES.map((l) => l.key)).toEqual([
      'known',
      'person',
      'vehicle',
      'wildlife',
      'incident',
      'motion',
    ]);
  });

  it('put pets, birds and quiet clips with plain motion', () => {
    expect(laneOf('animal')).toBe('motion');
    expect(laneOf('quiet')).toBe('motion');
    expect(laneOf('wildlife')).toBe('wildlife');
  });
});

describe('a merged mark', () => {
  it('wears the colour of its most pressing clip', () => {
    expect(leadTone([{ tone: 'muted' }, { tone: 'series-1' }, { tone: 'danger' }])).toBe('danger');
    expect(leadTone([{ tone: 'series-2' }, { tone: 'series-3' }])).toBe('series-3');
    expect(leadTone([{ tone: 'muted' }])).toBe('muted');
  });
});

describe('keys between marks', () => {
  it('move one mark at a time and stop at the ends', () => {
    expect(step(0, 4, 'ArrowRight')).toBe(1);
    expect(step(3, 4, 'ArrowRight')).toBe(3);
    expect(step(0, 4, 'ArrowLeft')).toBe(0);
    expect(step(2, 4, 'Home')).toBe(0);
    expect(step(1, 4, 'End')).toBe(3);
  });

  it('leave other keys to the browser', () => {
    expect(step(1, 4, 'Enter')).toBeNull();
    expect(step(0, 0, 'ArrowRight')).toBeNull();
  });
});

describe('the bar chart scale', () => {
  it('rounds the top up to a whole number of 1, 2 or 5 step ticks', () => {
    expect(niceScale(0).max).toBe(4);
    expect(niceScale(7).max).toBe(8);
    expect(niceScale(13).max).toBe(15);
    expect(niceScale(130).max).toBe(150);
  });

  it('gives whole-number ticks from zero to the top', () => {
    expect(niceScale(13).ticks).toEqual([0, 5, 10, 15]);
    expect(niceScale(3).ticks).toEqual([0, 1, 2, 3, 4]);
  });

  it('stacks the kinds in the given order and skips empty ones', () => {
    expect(stack({ vehicle: 2, known: 1, person: 0 }, ['known', 'person', 'vehicle'])).toEqual([
      { key: 'known', y0: 0, y1: 1 },
      { key: 'vehicle', y0: 1, y1: 3 },
    ]);
  });
});
