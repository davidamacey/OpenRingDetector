import { describe, expect, it } from 'vitest';
import type { Stage } from './api/client';
import { duration } from './format';
import { analysisMs, clipBars, deviceChip, stageBars } from './how';

const stage = (key: string, timing: Stage['timing']): Stage => ({
  key,
  title: key,
  does: '',
  on: true,
  models: [],
  settings: [],
  facts: [],
  timing,
});

describe('how it works', () => {
  it('puts every timed stage on the scale of the slowest tenth', () => {
    const bars = stageBars([
      stage('ring', null),
      stage('detect', { median_ms: 50, p90_ms: 100, clips: 9 }),
      stage('embed', { median_ms: 100, p90_ms: 200, clips: 9 }),
    ]);
    expect(bars.map((b) => [b.key, b.share, b.slow])).toEqual([
      ['detect', 0.25, 0.5],
      ['embed', 0.5, 1],
    ]);
  });

  it('gives no bars before anything was timed', () => {
    expect(stageBars([stage('ring', null)])).toEqual([]);
  });

  it('times a clip without its description, which comes later', () => {
    const times = [
      { key: 'decode', title: 'Frames', ms: 800 },
      { key: 'detect', title: 'Objects', ms: 200 },
      { key: 'describe', title: 'Description', ms: 4000 },
    ];
    expect(analysisMs(times)).toBe(1000);
    expect(clipBars(times).map((b) => b.share)).toEqual([0.2, 0.05, 1]);
  });

  it('says plainly when the monitor has not said where a model runs', () => {
    expect(deviceChip(null).label).toBe('Not reported yet');
    expect(deviceChip('Graphics card (CUDA)').chip).toBe('chip-success');
    expect(deviceChip("Anthropic's servers").chip).toBe('chip-warn');
    expect(deviceChip('Processor').chip).toBe('');
  });

  it('writes short times in milliseconds and long ones in seconds', () => {
    expect(duration(84.4)).toBe('84 ms');
    expect(duration(1234)).toBe('1.2 s');
  });
});
