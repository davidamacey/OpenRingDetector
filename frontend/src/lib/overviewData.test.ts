import { describe, expect, it } from 'vitest';
import type { Visit } from './api/client';
import { lately, pictureLine } from './overviewData';

const visit = (subject: string, arrived_at: string) =>
  ({
    uuid: `${subject}-${arrived_at}`,
    subject,
    subject_uuid: subject,
    arrived_at,
    departed_at: null,
    paid_at: null,
  }) as Visit;

describe('known lately', () => {
  const week = '2026-12-16T05:00:00Z';

  it('gives each subject once, with its newest visit, newest subject first', () => {
    const out = lately(
      [
        visit('Housekeeper', '2026-12-22T15:00:00Z'),
        visit('Plumber', '2026-12-20T15:00:00Z'),
        visit('Housekeeper', '2026-12-18T15:00:00Z'),
      ],
      week
    );
    expect(out.map((k) => k.subject)).toEqual(['Housekeeper', 'Plumber']);
    expect(out[0].last_visit?.arrived_at).toBe('2026-12-22T15:00:00Z');
  });

  it('counts only the visits of the last seven days', () => {
    const out = lately(
      [
        visit('Housekeeper', '2026-12-22T15:00:00Z'),
        visit('Housekeeper', '2026-12-18T15:00:00Z'),
        visit('Housekeeper', '2026-12-10T15:00:00Z'),
      ],
      week
    );
    expect(out[0].visits_this_week).toBe(2);
  });
});

describe('the line under the camera picture', () => {
  const now = new Date('2026-12-22T15:00:00Z');
  const at = '2026-12-19T15:00:00Z';

  it('says where it came from, when it was and how old it is', () => {
    expect(pictureLine({ event: 'e1', at }, 'Dec 19, 10:00 AM', now)).toBe(
      'Last clip, Dec 19, 10:00 AM (3 days ago)'
    );
    expect(pictureLine({ event: null, at }, 'Dec 19, 10:00 AM', now)).toBe(
      'Live picture Dec 19, 10:00 AM (3 days ago)'
    );
  });
});
