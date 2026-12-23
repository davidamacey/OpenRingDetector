<!-- Today at the house as one small day bar, with what it held and the way to yesterday. -->
<script lang="ts">
  import { shiftDay } from '#lib/activity.js';
  import { stripMark } from '#lib/activityData.js';
  import { dayHref } from '#lib/events.js';
  import { ago } from '#lib/format.js';
  import type { Today } from '#lib/overviewData.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import DayStrip from '../activity/DayStrip.svelte';
  import ErrorState from '../ui/ErrorState.svelte';
  import Icon from '../ui/Icon.svelte';

  let {
    today,
    error,
    lastMotion,
    onretry,
  }: {
    today: Today | undefined;
    error: string;
    lastMotion: string | null;
    onretry: () => void;
  } = $props();

  const key = $derived(house.clock.dayKey(new Date()));
  const COUNTED = [
    ['known', 'known'],
    ['person', 'with people'],
    ['wildlife', 'wildlife'],
    ['incident', 'to check'],
  ] as const;
</script>

<section class="surface p-4" aria-labelledby="today">
  <div class="mb-3 flex items-center justify-between gap-2">
    <h2 id="today" class="text-title font-semibold">Today</h2>
    <a
      href={dayHref(key)}
      class="flex items-center gap-0.5 text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
    >
      Open the day <Icon name="chevron-right" size={14} />
    </a>
  </div>
  {#if error}
    <ErrorState message={error} {onretry} />
  {:else if !today}
    <div class="grid gap-2" role="status" aria-label="Loading">
      <div class="shimmer h-4 rounded-chip bg-surface-2"></div>
      <div class="shimmer h-9 rounded-control bg-surface-2"></div>
      <div class="shimmer h-4 w-2/3 rounded-chip bg-surface-2"></div>
    </div>
  {:else}
    <DayStrip
      start={today.starts_at}
      end={today.ends_at}
      lanes={[]}
      marks={today.marks.map(stripMark)}
      compact
      label="Today, {today.marks.length} clips"
    />
    <div class="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-body">
      {#if today.marks.length}
        <a href={dayHref(key)} class="font-medium tabular-nums hover:text-accent-text">
          {today.marks.length}
          {today.marks.length === 1 ? 'clip' : 'clips'}
        </a>
        {#each COUNTED as [category, words] (category)}
          {#if today.counts[category]}
            <a href={dayHref(key)} class="text-fg-2 tabular-nums hover:text-accent-text">
              {today.counts[category]}
              {words}
            </a>
          {/if}
        {/each}
      {:else}
        <span class="text-fg-2">
          {lastMotion ? `Quiet. Last motion ${ago(lastMotion)}.` : 'Quiet.'}
        </span>
      {/if}
      <a
        href={dayHref(shiftDay(key, -1))}
        class="ml-auto flex items-center gap-0.5 text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
      >
        Yesterday <Icon name="chevron-right" size={14} />
      </a>
    </div>
  {/if}
</section>
