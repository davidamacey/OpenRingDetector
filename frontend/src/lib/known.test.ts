import { describe, expect, it } from 'vitest';
import type { Detection, Subject, Visit } from './api/client';
import { Clock } from './format';
import {
  backTo,
  boxLabel,
  panelFor,
  recognised,
  rulesLine,
  stay,
  statement,
  toName,
} from './known';

const box = (over: Partial<Detection>) =>
  ({
    uuid: 'd',
    label: 'car',
    score: 0.9,
    subject: null,
    subject_uuid: null,
    subject_score: null,
    teachable: 'vehicle',
    ...over,
  }) as Detection;
const housekeeper = { subject: 'Housekeeper', subject_uuid: 's1', subject_score: 0.94 };
const visit = (over: Partial<Visit>) =>
  ({
    uuid: 'v',
    arrived_at: '2026-03-02T15:00:00Z',
    departed_at: null,
    ...over,
  }) as Visit;
const clock = new Clock('UTC');
const now = new Date('2026-03-10T12:00:00Z');

describe('a recognised car or person', () => {
  it('is stated, not asked about', () => {
    const d = box(housekeeper);
    expect(statement(d, { description: 'Red Alfa Romeo Stelvio' })).toBe(
      'Housekeeper, Red Alfa Romeo Stelvio, 94% match'
    );
    expect(statement(box({ ...housekeeper, subject_score: null }), { description: '' })).toBe(
      'Housekeeper'
    );
  });

  it('gets the known panel; only an unnamed one is asked who it is', () => {
    expect(panelFor(box(housekeeper))).toBe('known');
    expect(panelFor(box({}))).toBe('name');
    expect(panelFor(box({ label: 'dog', teachable: null }))).toBe('other');
    const frame = [box({ ...housekeeper, uuid: 'a' }), box({ uuid: 'b' }), box({ uuid: 'c' })];
    expect(toName(frame).map((d) => d.uuid)).toEqual(['b', 'c']);
  });

  it('is told once per subject, from its surest picture still stored', () => {
    const frames = [
      {
        available: true,
        detections: [box({ ...housekeeper, uuid: 'a', subject_score: 0.8 }), box({ uuid: 'x' })],
      },
      { available: true, detections: [box({ ...housekeeper, uuid: 'b' })] },
      { available: false, detections: [box({ ...housekeeper, uuid: 'c', subject_score: 1 })] },
    ];
    expect(recognised(frames).map((d) => d.uuid)).toEqual(['b']);
    expect(recognised(frames.slice(2)).map((d) => d.uuid)).toEqual(['c']);
  });
});

describe('the boxes on a picture', () => {
  it('each read as a whole label, not run together', () => {
    expect(boxLabel(box(housekeeper))).toBe('Housekeeper, car, 94% match');
    expect(boxLabel(box({}))).toBe('Car, not named yet');
    expect(boxLabel(box({ label: 'dog', teachable: null }))).toBe('Dog');
  });
});

describe('a visit', () => {
  it('says when it began and whether it is over', () => {
    expect(stay(visit({}), clock, now)).toBe('Arrived Mon, Mar 2, 3:00 PM, still here');
    expect(stay(visit({ departed_at: '2026-03-02T17:30:00Z' }), clock, now)).toBe(
      'Arrived Mon, Mar 2, 3:00 PM, left 5:30 PM'
    );
  });
});

describe('back from a clip', () => {
  it('names the page it came from', () => {
    const names = { s1: 'Housekeeper' };
    expect(backTo('/known/s1', names)).toEqual({ href: '/known/s1', label: 'Housekeeper' });
    expect(backTo('/visits?filter=unpaid', names)).toEqual({
      href: '/visits?filter=unpaid',
      label: 'Visits',
    });
    expect(backTo('/timeline?category=known', names).label).toBe('Timeline');
    expect(backTo('/', names).label).toBe('Overview');
    expect(backTo('/events/other', names)).toEqual({ href: '/events/other', label: 'Back' });
    expect(backTo('/visits/v1', names)).toEqual({ href: '/visits/v1', label: 'Visit' });
    expect(backTo('/activity?day=2026-12-21', names).label).toBe('Activity');
  });

  it('goes to visits from a visit opened from outside', () => {
    expect(backTo(undefined, {}, { href: '/visits', label: 'Visits' })).toEqual({
      href: '/visits',
      label: 'Visits',
    });
  });

  it('goes to the timeline when the clip was opened from outside', () => {
    expect(backTo(undefined, {})).toEqual({ href: '/timeline', label: 'Timeline' });
  });
});

describe('what a subject does', () => {
  it('reads as one line, as the owner set it', () => {
    const s = {
      notify_arrival: true,
      notify_departure: true,
      pay_on_departure: true,
      pay_amount: '150.00',
    } as Subject;
    expect(rulesLine(s)).toBe('Tells you on arrival and departure; reminds you to pay $150.00');
    expect(rulesLine({ ...s, notify_arrival: false, pay_amount: null })).toBe(
      'Tells you on departure; reminds you to pay'
    );
    expect(rulesLine({ ...s, notify_departure: false, pay_on_departure: false })).toBe(
      'Tells you on arrival'
    );
    expect(
      rulesLine({ ...s, notify_arrival: false, notify_departure: false, pay_on_departure: false })
    ).toBe('Keeps its visits without telling you');
  });
});
