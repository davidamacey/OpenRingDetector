import { describe, expect, it } from 'vitest';
import type { Detection, Subject } from './api/client';
import {
  backTo,
  boxLabel,
  likelihood,
  panelFor,
  recognised,
  reviewQuestion,
  rulesLine,
  statement,
  toName,
  unnamedLabels,
  writtenBy,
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

describe('a recognised car or person', () => {
  it('is stated, not asked about', () => {
    const d = box(housekeeper);
    expect(statement(d, { description: 'Red SUV' })).toBe('Housekeeper, Red SUV');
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

describe('how sure a match is', () => {
  it('is said in words, never as a number', () => {
    expect(likelihood(0.94)).toBe('Sure');
    expect(likelihood(0.8)).toBe('Sure');
    expect(likelihood(0.79)).toBe('Likely');
    expect(likelihood(0.6)).toBe('Likely');
    expect(likelihood(0.59)).toBe('Maybe');
  });
});

describe('the boxes on a picture', () => {
  it('each read as a whole label, not run together', () => {
    expect(boxLabel(box(housekeeper))).toBe('Housekeeper, car, sure');
    expect(boxLabel(box({}))).toBe('Car, not named yet');
    expect(boxLabel(box({ label: 'dog', teachable: null }))).toBe('Dog');
  });
});

describe('the unnamed boxes of a picture', () => {
  it('are told apart by where they are when they share a label', () => {
    const left = box({ uuid: 'l', x: 0.05, w: 0.2 });
    const right = box({ uuid: 'r', x: 0.7, w: 0.2 });
    const person = box({ uuid: 'p', label: 'person', teachable: 'person', x: 0.4, w: 0.1 });
    expect(unnamedLabels([right, left, person])).toEqual([
      { detection: right, label: 'Car, right' },
      { detection: left, label: 'Car, left' },
      { detection: person, label: 'Person' },
    ]);
    const middle = box({ uuid: 'm', x: 0.4, w: 0.2 });
    // Two cars close together are still told apart, by their order from the left.
    const near = box({ uuid: 'n', x: 0.45, w: 0.2 });
    expect(unnamedLabels([near, middle]).map((n) => n.label)).toEqual(['Car, right', 'Car, left']);
    expect(unnamedLabels([right, middle, left]).map((n) => n.label)).toEqual([
      'Car, right',
      'Car, middle',
      'Car, left',
    ]);
    const four = [0.1, 0.3, 0.5, 0.7].map((x, i) => box({ uuid: `c${i}`, x, w: 0.1 }));
    expect(unnamedLabels(four.toReversed()).map((n) => n.label)).toEqual([
      'Car 4',
      'Car 3',
      'Car 2',
      'Car 1',
    ]);
  });
});

describe('who wrote a description', () => {
  it('is the kind of model, never its internal name', () => {
    expect(writtenBy('claude-haiku-4-5')).toBe('Claude');
    expect(writtenBy('gpt-5-mini')).toBe('OpenAI');
    expect(writtenBy('gemma3:12b-it-qat')).toBe('Local model');
    expect(writtenBy(null)).toBe('Ring');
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

describe('a match the monitor is not sure of', () => {
  it('is put as a question about the one it may be', () => {
    expect(reviewQuestion('Housekeeper')).toBe('Is this Housekeeper?');
  });
});
