import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import MonthCard from './components/wildlife/MonthCard.svelte';
import SnowCard from './components/wildlife/SnowCard.svelte';
import { monthSummary, monthTitle, shotPicture, type Shot, type WildlifeMonth } from './wildlife';

const shot = (over: Partial<Shot> = {}): Shot => ({
  event: 'e1',
  at: '2026-11-03T12:00:00Z',
  score: 0.9,
  frame: 'f1',
  has_clip: true,
  has_poster: true,
  ...over,
});

const november: WildlifeMonth = {
  month: '2026-11',
  species: [
    { label: 'bear', clips: 1, best: [shot()] },
    { label: 'deer', clips: 12, best: [shot({ event: 'e2', frame: null })] },
  ],
};

describe('the wildlife log', () => {
  it('names a month and counts its animals', () => {
    expect(monthTitle('2026-11')).toBe('November 2026');
    expect(monthSummary(november)).toBe('1 bear clip, 12 deer clips');
  });

  it('shows the frame of the best shot, else the clip picture, else none', () => {
    expect(shotPicture(shot())).toBe('/api/frames/f1?w=480');
    expect(shotPicture(shot({ frame: null }))).toBe('/api/events/e1/poster?w=480');
    expect(shotPicture(shot({ frame: null, has_poster: false }))).toBeUndefined();
  });

  it('draws a month with a picture that opens each best clip', () => {
    const { body } = render(MonthCard, { props: { month: november } });
    expect(body).toContain('November 2026');
    expect(body).toContain('href="/events/e1"');
    expect(body).toContain('href="/events/e2"');
    expect(body).toContain('/api/frames/f1?w=480');
    expect(body).toContain('12 clips');
  });

  it('says the snow line and shows one picture per morning', () => {
    const { body } = render(SnowCard, {
      props: {
        report: {
          on: true,
          line: 'Snow on the ground, pictured at 7:02 AM today.',
          items: [{ uuid: 'p1', day: '2026-12-22', at: '2026-12-22T12:02:00Z', camera: 'Porch' }],
          next: null,
        },
      },
    });
    expect(body).toContain('Snow on the ground, pictured at 7:02 AM today.');
    expect(body).toContain('/api/snow/p1/picture');
  });

  it('says when there is no snow picture yet', () => {
    const { body } = render(SnowCard, {
      props: { report: { on: false, line: 'No snow on the ground.', items: [], next: null } },
    });
    expect(body).toContain('No snow on the ground.');
    expect(body).toContain('No morning pictures yet');
  });
});
