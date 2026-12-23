/** The "How it works" page and the per-clip panel: bars on one scale, and where a model runs. */
import type { Processing, Stage } from './api/client';

export interface Bar {
  key: string;
  title: string;
  ms: number;
  /** Width of the bar, 0 to 1 of the longest. */
  share: number;
  /** The slowest tenth begins here, as a share; only over many clips. */
  slow?: number;
  slowMs?: number;
}

/** The timed stages of the monitor, medians as bars, with the 90th percentile as a tick. */
export function stageBars(stages: Stage[]): Bar[] {
  const timed = stages.flatMap((s) => (s.timing ? [{ s, t: s.timing }] : []));
  const scale = Math.max(...timed.map(({ t }) => t.p90_ms), 1);
  return timed.map(({ s, t }) => ({
    key: s.key,
    title: s.title,
    ms: t.median_ms,
    share: t.median_ms / scale,
    slow: t.p90_ms / scale,
    slowMs: t.p90_ms,
  }));
}

/** One clip's stage times, the longest full width. */
export function clipBars(stages: Processing['stages']): Bar[] {
  const scale = Math.max(...stages.map((s) => s.ms), 1);
  return stages.map((s) => ({ key: s.key, title: s.title, ms: s.ms, share: s.ms / scale }));
}

/** The time the monitor spent on the clip itself; the description comes later. */
export function analysisMs(stages: Processing['stages']): number {
  return stages.filter((s) => s.key !== 'describe').reduce((sum, s) => sum + s.ms, 0);
}

/** The chip of a model's device. */
export function deviceChip(device: string | null): { label: string; chip: string } {
  if (device === null) return { label: 'Not reported yet', chip: '' };
  if (device.startsWith('Graphics')) return { label: device, chip: 'chip-success' };
  if (device.endsWith('servers')) return { label: device, chip: 'chip-warn' };
  return { label: device, chip: '' };
}
