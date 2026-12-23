/** The describing models on Setup: their order, what is saved, and how the last try went. */
import type { LlmProvider, LlmProvidersEdit } from './api/client';
import { ago, duration } from './format';

/** A new list with the one at `index` moved one place; the same order past either end. */
export function move<T>(list: T[], index: number, by: -1 | 1): T[] {
  const to = index + by;
  if (to < 0 || to >= list.length) return [...list];
  const moved = [...list];
  [moved[index], moved[to]] = [moved[to], moved[index]];
  return moved;
}

/** A model or address the same as .env's is sent empty, so a later .env change still counts. */
function own(value: string | null, fallback: string | null): string {
  const given = (value ?? '').trim();
  return given === (fallback ?? '') ? '' : given;
}

export function toEdit(list: LlmProvider[]): LlmProvidersEdit {
  return {
    providers: list.map((p) => ({
      name: p.name,
      enabled: p.enabled,
      model: own(p.model, p.default_model),
      url: p.name === 'local' ? own(p.url, p.default_url) : '',
    })),
  };
}

export function changed(draft: LlmProvider[], saved: LlmProvider[]): boolean {
  return JSON.stringify(toEdit(draft)) !== JSON.stringify(toEdit(saved));
}

export function lastTry(
  p: LlmProvider,
  now = new Date()
): { tone: 'ok' | 'error' | 'none'; text: string } {
  const ok = p.last_ok_at ? new Date(p.last_ok_at).getTime() : 0;
  const failed = p.last_error_at ? new Date(p.last_error_at).getTime() : 0;
  if (!ok && !failed) return { tone: 'none', text: 'Not asked yet' };
  if (ok >= failed) {
    const took = p.last_latency_ms === null ? '' : `, in ${duration(p.last_latency_ms)}`;
    return { tone: 'ok', text: `Worked ${ago(new Date(ok), now)}${took}` };
  }
  return { tone: 'error', text: `Failed ${ago(new Date(failed), now)}: ${p.last_error}` };
}
