import { describe, expect, it } from 'vitest';
import type { CabinEvent } from './api/client';
import { headline } from './events';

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
