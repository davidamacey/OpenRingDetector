import { describe, expect, it } from 'vitest';
import type { Visit } from './api/client';
import { Clock } from './format';
import {
  arrivalLabel,
  historyGrid,
  monthGroups,
  paySentence,
  sentences,
  stayLabel,
  statsFrom,
  type SubjectStats,
} from './patterns';

const clock = new Clock('America/New_York');
const visit = (uuid: string, arrived: string, over: Partial<Visit> = {}) =>
  ({
    uuid,
    subject: 'Housekeeper',
    subject_uuid: 's1',
    arrived_at: arrived,
    departed_at: new Date(Date.parse(arrived) + 3.5 * 3_600_000).toISOString(),
    minutes: 210,
    payment_due: false,
    amount: '150.00',
    paid_at: null,
    from_history: false,
    ...over,
  }) as Visit;

const stats = (over: Partial<SubjectStats>): SubjectStats => ({
  per_week: [
    { week_start: '2026-11-30', visits: 1 },
    { week_start: '2026-12-07', visits: 2 },
    { week_start: '2026-12-14', visits: 2 },
    { week_start: '2026-12-21', visits: 0 },
  ],
  usual_weekdays: [1, 4],
  usual_arrival: '09:53',
  median_minutes: 212,
  per_month: [],
  ...over,
});

describe('pattern sentences', () => {
  it('say nothing under three visits', () => {
    const few = stats({ per_week: [{ week_start: '2026-12-21', visits: 2 }] });
    expect(sentences(few)).toEqual([]);
  });

  it('name the usual days, arrival, stay and recent visits', () => {
    expect(sentences(stats({}))).toEqual([
      'Usually Tuesday and Friday',
      'Arrives around 10 AM',
      'Stays about 3 h 30 min',
      '5 visits in the last 4 weeks',
    ]);
    expect(sentences(stats({ usual_weekdays: [0, 2, 4] }))[0]).toBe(
      'Usually Monday, Wednesday and Friday'
    );
    expect(sentences(stats({ usual_weekdays: [], usual_arrival: null }))).toEqual([
      'Stays about 3 h 30 min',
      '5 visits in the last 4 weeks',
    ]);
  });

  it('round the arrival to the quarter hour', () => {
    expect(arrivalLabel('09:53')).toBe('10 AM');
    expect(arrivalLabel('10:20')).toBe('10:15 AM');
    expect(arrivalLabel('13:07')).toBe('1 PM');
    expect(arrivalLabel('23:55')).toBe('12 AM');
  });

  it('round a stay to five minutes, or a quarter hour past an hour', () => {
    expect(stayLabel(212)).toBe('3 h 30 min');
    expect(stayLabel(68)).toBe('1 h 15 min');
    expect(stayLabel(23)).toBe('25 min');
    expect(stayLabel(2)).toBe('5 min');
  });
});

describe('patterns worked out from the visits', () => {
  const today = '2026-12-22'; // a Tuesday
  const visits = [
    visit('d', '2026-12-18T14:55:00Z'), // Fri 9:55 AM
    visit('c', '2026-12-15T15:05:00Z'), // Tue 10:05 AM
    visit('b', '2026-12-11T15:00:00Z', { paid_at: '2026-12-12T15:00:00Z' }), // Fri
    visit('a', '2026-12-08T15:10:00Z', { payment_due: true }), // Tue
    visit('old', '2026-09-01T15:00:00Z'),
  ];

  it('count weeks from Monday, oldest first, up to this week', () => {
    const s = statsFrom(visits, clock, 4, today);
    expect(s.per_week).toEqual([
      { week_start: '2026-11-30', visits: 0 },
      { week_start: '2026-12-07', visits: 2 },
      { week_start: '2026-12-14', visits: 2 },
      { week_start: '2026-12-21', visits: 0 },
    ]);
  });

  it('find the usual days, the middle arrival and the middle stay', () => {
    const s = statsFrom(visits, clock, 4, today);
    expect(s.usual_weekdays).toEqual([1, 4]);
    expect(s.usual_arrival).toBe('10:02');
    expect(s.median_minutes).toBe(210);
  });

  it('total each month: paid and still to pay', () => {
    const s = statsFrom(visits, clock, 4, today);
    expect(s.per_month.at(-1)).toEqual({
      month: '2026-12-01',
      visits: 4,
      paid_total: '150.00',
      unpaid_total: '150.00',
    });
  });

  it('leave the habits out under three visits', () => {
    const s = statsFrom(visits.slice(0, 2), clock, 4, today);
    expect([s.usual_weekdays, s.usual_arrival, s.median_minutes]).toEqual([[], null, null]);
  });
});

describe('the pay log', () => {
  const rows = [
    visit('c', '2026-12-15T15:00:00Z', { payment_due: true }),
    visit('b', '2026-12-11T15:00:00Z', { paid_at: '2026-12-12T15:00:00Z' }),
    visit('a', '2026-11-27T15:00:00Z', { paid_at: '2026-11-28T15:00:00Z' }),
  ];

  it('groups visits by month with subtotals', () => {
    const groups = monthGroups(rows, clock, []);
    expect(groups.map((g) => [g.label, g.visits.length, g.paid, g.owed])).toEqual([
      ['December 2026', 2, 150, 150],
      ['November 2026', 1, 150, 0],
    ]);
  });

  it("takes a month's totals from the server when it sent them", () => {
    const totals = [{ month: '2026-12-01', visits: 5, paid_total: '600', unpaid_total: '0' }];
    expect(monthGroups(rows, clock, totals)[0]).toMatchObject({ paid: 600, owed: 0, count: 5 });
  });

  it('sums up what was paid last and what is still to pay', () => {
    const months = [
      { month: '2026-11-01', visits: 4, paid_total: '600.00', unpaid_total: '0' },
      { month: '2026-12-01', visits: 1, paid_total: '0', unpaid_total: '150.00' },
    ];
    expect(paySentence(months)).toBe('Paid $600.00 in November, $150.00 to pay');
    expect(paySentence(months.slice(0, 1))).toBe('Paid $600.00 in November');
    expect(paySentence([])).toBe('');
  });
});

describe('the eight-week strip', () => {
  const now = new Date('2026-12-22T20:00:00Z');

  it('puts the newest week on top, Monday first, days to come marked', () => {
    const grid = historyGrid([], clock, 8, '2026-12-22', now);
    expect(grid).toHaveLength(8);
    expect(grid[0].week).toBe('2026-12-21');
    expect(grid[7].week).toBe('2026-11-02');
    expect(grid[0].days.map((d) => d.future)).toEqual([false, false, true, true, true, true, true]);
  });

  it('draws a stay as a band between 6 AM and 10 PM of its day', () => {
    // 10 AM to 2 PM in New York on Tuesday 15 December.
    const v = visit('c', '2026-12-15T15:00:00Z', { departed_at: '2026-12-15T19:00:00Z' });
    const tuesday = historyGrid([v], clock, 8, '2026-12-22', now)[1].days[1];
    expect(tuesday.day).toBe('2026-12-15');
    expect(tuesday.bands).toEqual([{ uuid: 'c', left: 0.25, width: 0.25 }]);
  });

  it('splits a stay over midnight between its two days', () => {
    const v = visit('n', '2026-12-16T02:00:00Z', { departed_at: '2026-12-16T13:00:00Z' });
    const week = historyGrid([v], clock, 8, '2026-12-22', now)[1].days;
    expect(week[1].bands).toEqual([{ uuid: 'n', left: 0.9375, width: 0.0625 }]); // 9 PM to 10 PM
    expect(week[2].bands).toEqual([{ uuid: 'n', left: 0, width: 0.125 }]); // 6 AM to 8 AM
  });

  it('keeps a stay at night as a sliver at the edge', () => {
    const v = visit('late', '2026-12-15T04:00:00Z', { departed_at: '2026-12-15T04:30:00Z' });
    const band = historyGrid([v], clock, 8, '2026-12-22', now)[1].days[0].bands[0];
    expect(band).toEqual({ uuid: 'late', left: 1, width: 0 });
  });

  it('keeps the house clock across the spring change', () => {
    // 10 AM to 2 PM daylight time on Monday 9 March, the day after the clocks went forward.
    const v = visit('dst', '2026-03-09T14:00:00Z', { departed_at: '2026-03-09T18:00:00Z' });
    const week = historyGrid([v], clock, 1, '2026-03-09', new Date('2026-03-09T20:00:00Z'))[0];
    expect(week.days[0].bands).toEqual([{ uuid: 'dst', left: 0.25, width: 0.25 }]);
  });

  it('runs a visit still going on to now', () => {
    const v = visit('here', '2026-12-22T16:00:00Z', { departed_at: null }); // 11 AM, now 3 PM
    const band = historyGrid([v], clock, 8, '2026-12-22', now)[0].days[1].bands[0];
    expect(band).toEqual({ uuid: 'here', left: 0.3125, width: 0.25 });
  });
});
