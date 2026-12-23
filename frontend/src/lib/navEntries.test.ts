import { describe, expect, it } from 'vitest';
import { currentEntry, NAV, TABS } from './navEntries';

describe('the nav entry', () => {
  it('of a clip is the page it was opened from, else the timeline', () => {
    expect(currentEntry('/events/e1', '/visits')).toBe('/visits');
    expect(currentEntry('/events/e1', '/activity')).toBe('/activity');
    expect(currentEntry('/events/e1', '')).toBe('/timeline');
    expect(currentEntry('/events/e1')).toBe('/timeline');
  });

  it('of a visit is Visits, and of a subject Known', () => {
    expect(currentEntry('/visits/v1')).toBe('/visits');
    expect(currentEntry('/known/s1')).toBe('/known');
    expect(currentEntry('/activity')).toBe('/activity');
    expect(currentEntry('/system/how')).toBe('/system');
    expect(currentEntry('/')).toBe('/');
  });

  it('puts the house first and five tabs on a phone', () => {
    expect(NAV.map((g) => g.label)).toEqual(['House', 'Find', 'Teach', 'System']);
    expect(NAV[0].items.map((i) => i.label)).toEqual(['Overview', 'Activity', 'Visits']);
    expect(TABS).toEqual(['/', '/activity', '/visits', '/known', '/timeline']);
  });
});
