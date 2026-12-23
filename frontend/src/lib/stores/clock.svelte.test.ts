import { flushSync } from 'svelte';
import { describe, expect, it } from 'vitest';
import { house } from './clock.svelte';
import { system } from './house.svelte';

type System = NonNullable<typeof system.data>;
const answer = (timezone: string) => ({ timezone, waiting: 0 }) as unknown as System;

/** How often an effect that reads the clock runs while `change` is applied. */
function runs(change: () => void): number {
  let count = 0;
  const stop = $effect.root(() => {
    $effect(() => {
      void house.clock;
      count++;
    });
  });
  flushSync();
  change();
  flushSync();
  stop();
  return count - 1;
}

describe('the house clock', () => {
  it('does not wake its readers when a poll brings the same time zone', () => {
    system.data = answer('America/New_York');
    expect(runs(() => (system.data = answer('America/New_York')))).toBe(0);
  });

  it('follows a change of time zone', () => {
    system.data = answer('America/New_York');
    expect(runs(() => (system.data = answer('Europe/Berlin')))).toBe(1);
    expect(house.clock.dayKey('2026-01-01T23:30:00Z')).toBe('2026-01-02');
  });
});
