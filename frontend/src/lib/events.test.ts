import { describe, expect, it } from 'vitest';
import type { CabinEvent } from './api/client';
import { dayHref, foldQuiet, headline, isQuiet, quietRun } from './events';

const event = (over: Partial<CabinEvent>) =>
  ({
    kind: 'motion',
    status: 'done',
    category: 'quiet',
    labels: {},
    subjects: [],
    alerts: [],
    incident: null,
    ...over,
  }) as CabinEvent;

describe('the headline of an event', () => {
  it('is never empty, even for an accident nothing was recognised in', () => {
    expect(headline(event({ category: 'incident', incident: 'likely' }))).toBe(
      'Likely accident or damage'
    );
    expect(headline(event({ category: 'incident', incident: 'possible' }))).toBe(
      'Possible accident or damage'
    );
  });

  it('names who it was before what was seen', () => {
    expect(headline(event({ category: 'known', subjects: ['Ann'], labels: { car: 1 } }))).toBe(
      'Ann'
    );
    expect(headline(event({ category: 'wildlife', labels: { bear: 1 } }))).toBe('1 bear');
  });
});

describe('a run of clips with nothing new', () => {
  const quiet = event({ category: 'quiet' });
  const bear = event({ category: 'wildlife', labels: { bear: 1 } });
  const snow = event({ category: 'quiet', alerts: ['Snow'] });

  it('folds into one row when two or more come together', () => {
    const rows = foldQuiet([quiet, quiet, quiet, bear, quiet], isQuiet);
    expect(rows.map((r) => (r.kind === 'quiet' ? `quiet ${r.events.length}` : 'clip'))).toEqual([
      'quiet 3',
      'clip',
      'clip',
    ]);
  });

  it('keeps a clip that set off an alert, such as snow, on its own', () => {
    expect(foldQuiet([quiet, snow, quiet], isQuiet).map((r) => r.kind)).toEqual([
      'clip',
      'clip',
      'clip',
    ]);
  });

  it('says how many and between which times', () => {
    expect(quietRun(6, '8:12 AM', '2:40 PM')).toBe('6 clips with nothing new, 8:12 AM to 2:40 PM');
  });
});

describe('the link to a day', () => {
  it('opens Activity on that day', () => {
    expect(dayHref('2026-12-22')).toBe('/activity?day=2026-12-22');
  });
});
