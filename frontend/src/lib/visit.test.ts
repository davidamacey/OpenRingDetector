import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Visit } from './api/client';
import { Clock } from './format';
import {
  closestClips,
  neighbours,
  NotesDraft,
  partOf,
  stayWindow,
  timesLine,
  visitState,
  weekGroups,
} from './visit';

const clock = new Clock('UTC');
const now = new Date('2026-12-22T18:00:00Z');
const visit = (over: Partial<Visit>) =>
  ({
    uuid: 'v',
    subject: 'Housekeeper',
    subject_uuid: 's1',
    camera: 'Side',
    arrived_at: '2026-12-22T10:02:00Z',
    last_seen_at: '2026-12-22T13:40:00Z',
    departed_at: '2026-12-22T13:40:00Z',
    departure_reason: 'seen_leaving',
    minutes: 218,
    payment_due: false,
    amount: null,
    paid_at: null,
    pay_url: '',
    pay_per_visit: false,
    from_history: false,
    arrival_event: 'a',
    departure_event: 'd',
    ...over,
  }) as Visit;

describe('the state of a visit', () => {
  it('is there now while it has not ended', () => {
    expect(visitState(visit({ departed_at: null }), clock, now)).toEqual({
      key: 'here',
      label: 'There now',
      chip: 'chip-success',
    });
  });

  it('is to pay, with the amount, once it ended with a payment due', () => {
    const s = visitState(visit({ payment_due: true, amount: '150.00' }), clock, now);
    expect(s).toEqual({ key: 'to-pay', label: 'To pay $150.00', chip: 'chip-warn' });
    expect(visitState(visit({ payment_due: true }), clock, now).label).toBe('To pay');
  });

  it('says the day it was paid and how much', () => {
    const paid = visit({ amount: '150.00', paid_at: '2026-12-23T09:00:00Z' });
    expect(visitState(paid, clock, now).label).toBe('Paid Wed, Dec 23, $150.00');
    expect(visitState({ ...paid, amount: null }, clock, now).label).toBe('Paid Wed, Dec 23');
  });

  it('is a record only when it was found in old clips', () => {
    const old = visit({ from_history: true, pay_per_visit: true });
    expect(visitState(old, clock, now)).toEqual({
      key: 'history',
      label: 'Record only, found in old clips',
      chip: '',
    });
  });

  it('otherwise says how it ended', () => {
    expect(visitState(visit({}), clock, now).label).toBe('Seen leaving');
    expect(visitState(visit({ departure_reason: 'timeout' }), clock, now).label).toBe(
      'Not seen again'
    );
  });
});

describe('the times of a visit', () => {
  it('reads as one line: day, arrived, left, how long, where', () => {
    expect(timesLine(visit({}), clock, now)).toBe(
      'Tue, Dec 22 · arrived 10:02 AM · left 1:40 PM · 3 h 38 min · Side'
    );
  });

  it('says last seen when the departure was not seen', () => {
    expect(timesLine(visit({ departure_reason: 'gone' }), clock, now)).toContain(
      'last seen 1:40 PM'
    );
    expect(timesLine(visit({ from_history: true }), clock, now)).toContain('last seen 1:40 PM');
  });

  it('counts the time so far while it goes on', () => {
    expect(timesLine(visit({ departed_at: null, minutes: 0 }), clock, now)).toBe(
      'Tue, Dec 22 · arrived 10:02 AM · still here · 7 h 58 min so far · Side'
    );
  });

  it('is one moment for a visit seen once in history', () => {
    const once = visit({
      from_history: true,
      departed_at: '2026-12-22T10:02:00Z',
      minutes: 0,
    });
    expect(timesLine(once, clock, now)).toBe('Tue, Dec 22 · seen 10:02 AM · Side');
  });

  it('names the day of a departure on another day', () => {
    const long = visit({ departed_at: '2026-12-23T01:00:00Z', minutes: 898 });
    expect(timesLine(long, clock, now)).toContain('left Wed, Dec 23, 1:00 AM');
  });
});

describe('the bar around a stay', () => {
  it('reaches two hours either side', () => {
    expect(stayWindow('2026-12-22T10:00:00Z', '2026-12-22T14:00:00Z', now)).toEqual({
      start: '2026-12-22T08:00:00.000Z',
      end: '2026-12-22T16:00:00.000Z',
    });
  });

  it('is six hours wide at least, centred on the stay, on whole hours', () => {
    expect(stayWindow('2026-12-22T10:00:00Z', '2026-12-22T10:30:00Z', now)).toEqual({
      start: '2026-12-22T07:00:00.000Z',
      end: '2026-12-22T14:00:00.000Z',
    });
    expect(stayWindow('2026-12-22T18:33:00Z', '2026-12-22T18:33:00Z', now)).toEqual({
      start: '2026-12-22T15:00:00.000Z',
      end: '2026-12-22T22:00:00.000Z',
    });
  });

  it('runs to now while the visit goes on', () => {
    expect(stayWindow('2026-12-22T10:00:00Z', null, now).end).toBe('2026-12-22T20:00:00.000Z');
  });
});

describe('the visits either side', () => {
  const list = [{ uuid: 'c' }, { uuid: 'b' }, { uuid: 'a' }]; // newest first

  it('are the older one before and the newer one after', () => {
    expect(neighbours(list, 'b')).toEqual({ previous: 'a', next: 'c' });
    expect(neighbours(list, 'c')).toEqual({ previous: 'b', next: null });
    expect(neighbours(list, 'a')).toEqual({ previous: null, next: 'b' });
    expect(neighbours(list, 'x')).toEqual({ previous: null, next: null });
  });
});

describe('the clips either side of a clip', () => {
  const at = '2026-12-22T10:00:00Z';
  const clip = (uuid: string, occurred_at: string) => ({ uuid, occurred_at });

  it('are the nearest older and newer ones of the same house day', () => {
    const older = [clip('self', at), clip('o1', '2026-12-22T09:00:00Z')];
    const newer = [
      clip('n2', '2026-12-22T12:00:00Z'),
      clip('n1', '2026-12-22T11:00:00Z'),
      clip('self', at),
    ];
    expect(closestClips('self', at, older, newer, clock)).toEqual({ previous: 'o1', next: 'n1' });
  });

  it('stop at the end of the day', () => {
    const older = [clip('o1', '2026-12-21T23:00:00Z')];
    const newer = [clip('n1', '2026-12-23T00:30:00Z')];
    expect(closestClips('self', at, older, newer, clock)).toEqual({ previous: null, next: null });
  });
});

describe('a clip inside a visit', () => {
  it('names the visit it is part of', () => {
    const span = {
      uuid: 'v',
      subject: 'Housekeeper',
      subject_uuid: 's1',
      arrived_at: '2026-12-22T10:02:00Z',
      departed_at: '2026-12-22T13:40:00Z',
      paid: false,
    };
    expect(partOf(span, clock, now)).toBe(
      "Part of Housekeeper's visit, Today, 10:02 AM to 1:40 PM"
    );
    expect(partOf({ ...span, departed_at: span.arrived_at }, clock, now)).toBe(
      "Part of Housekeeper's visit, seen Today, 10:02 AM"
    );
    expect(partOf({ ...span, departed_at: null }, clock, now)).toBe(
      "Part of Housekeeper's visit, since Today, 10:02 AM"
    );
  });
});

describe('notes', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('save once, a moment after the typing stops, with the last text', async () => {
    const save = vi.fn(async () => {});
    const draft = new NotesDraft('', save, 1000);
    draft.change('t');
    draft.change('took');
    draft.change('took the key');
    expect(save).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1000);
    expect(save).toHaveBeenCalledOnce();
    expect(save).toHaveBeenCalledWith('took the key');
  });

  it('save at once on leaving the field, and not again for the same text', async () => {
    const save = vi.fn(async () => {});
    const draft = new NotesDraft('kept', save, 1000);
    await draft.flush();
    expect(save).not.toHaveBeenCalled();
    draft.change('kept, and more');
    await draft.flush();
    await vi.advanceTimersByTimeAsync(2000);
    expect(save).toHaveBeenCalledOnce();
  });

  it('keep the text after a failed save and send it again next time', async () => {
    const save = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue(undefined);
    const draft = new NotesDraft('', save, 1000);
    draft.change('spare key');
    await expect(draft.flush()).rejects.toThrow('offline');
    await draft.flush();
    expect(save).toHaveBeenCalledTimes(2);
    expect(save).toHaveBeenLastCalledWith('spare key');
  });
});

describe('the visits list', () => {
  it('groups visits by the week they began, Monday first, newest first', () => {
    const list = [
      visit({ uuid: 'c', arrived_at: '2026-12-22T10:00:00Z' }),
      visit({ uuid: 'b', arrived_at: '2026-12-18T10:00:00Z' }),
      visit({ uuid: 'a', arrived_at: '2026-12-01T10:00:00Z' }),
      visit({ uuid: 'old', arrived_at: '2025-12-30T10:00:00Z' }),
    ];
    expect(weekGroups(list, clock, now).map((g) => [g.label, g.visits.map((v) => v.uuid)])).toEqual(
      [
        ['This week', ['c']],
        ['Last week', ['b']],
        ['Week of Nov 30', ['a']],
        ['Week of Dec 29, 2025', ['old']],
      ]
    );
  });
});
