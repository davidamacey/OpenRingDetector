<!--
  Clips per day, stacked by kind (dataviz skill: one axis, recessive grid, bars at most 24 px with
  4 px rounded tops, a 2 px surface gap between segments, a legend, a tooltip per bar, a table
  view). Each bar opens its day.
-->
<script lang="ts">
  import { LANES, laneOf, niceScale, stack, type LaneKey } from '#lib/activity.js';
  import type { DayCount } from '#lib/activityData.js';
  import { dayHref } from '#lib/events.js';
  import { TONE_BG } from './DayStrip.svelte';
  import Icon from '../ui/Icon.svelte';

  let { days, label }: { days: DayCount[]; label: string } = $props();

  const ORDER = LANES.map((l) => l.key);
  const byLane = $derived(
    days.map((d) => {
      const counts: Partial<Record<LaneKey, number>> = {};
      for (const [category, n] of Object.entries(d.counts)) {
        const lane = laneOf(category as Parameters<typeof laneOf>[0]);
        counts[lane] = (counts[lane] ?? 0) + (n ?? 0);
      }
      const total = Object.values(counts).reduce((a, b) => a + (b ?? 0), 0);
      return { day: d.day, counts, total, segments: stack(counts, ORDER) };
    })
  );
  const scale = $derived(niceScale(Math.max(0, ...byLane.map((d) => d.total))));
  let table = $state(false);
  let tip = $state<number>();

  const fmt = (key: string, options: Intl.DateTimeFormatOptions) =>
    new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(
      new Date(`${key}T12:00:00Z`)
    );
  const long = (key: string) => fmt(key, { weekday: 'short', month: 'short', day: 'numeric' });
  // A date under the first bar and then about every week, so the labels never touch.
  const labelEvery = $derived(Math.max(1, Math.round(days.length / 4)));
</script>

<div class="flex flex-wrap items-center justify-between gap-2">
  <ul class="flex flex-wrap gap-x-3 gap-y-1 text-meta text-fg-2" aria-label="Kinds">
    {#each LANES as lane (lane.key)}
      <li class="flex items-center gap-1.5">
        {#if lane.tone === 'danger'}
          <Icon name="triangle-alert" size={12} class="text-danger-text" />
        {:else}
          <span class="size-2.5 rounded-chip {TONE_BG[lane.tone]}"></span>
        {/if}
        {lane.label}
      </li>
    {/each}
  </ul>
  <button type="button" class="btn-sm" aria-pressed={table} onclick={() => (table = !table)}>
    Table
  </button>
</div>

{#if table}
  <div class="mt-3 max-h-80 overflow-auto rounded-control border border-line">
    <table class="w-full text-meta tabular-nums">
      <caption class="sr-only">{label}</caption>
      <thead class="sticky top-0 bg-surface-2 text-fg-2">
        <tr>
          <th scope="col" class="p-2 text-left font-medium">Day</th>
          {#each LANES as lane (lane.key)}
            <th scope="col" class="p-2 text-right font-medium">{lane.label}</th>
          {/each}
          <th scope="col" class="p-2 text-right font-medium">All</th>
        </tr>
      </thead>
      <tbody>
        {#each byLane.toReversed() as d (d.day)}
          <tr class="border-t border-line">
            <th scope="row" class="p-2 text-left font-normal">
              <a class="text-accent-text hover:underline" href={dayHref(d.day)}>{long(d.day)}</a>
            </th>
            {#each LANES as lane (lane.key)}
              <td class="p-2 text-right {d.counts[lane.key] ? '' : 'text-fg-3'}">
                {d.counts[lane.key] ?? 0}
              </td>
            {/each}
            <td class="p-2 text-right font-medium">{d.total}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
{:else}
  <figure class="mt-3 grid grid-cols-[1.75rem_minmax(0,1fr)] gap-x-2" aria-label={label}>
    <!-- One axis, its numbers and hairlines. -->
    <div class="relative h-40 text-caption text-fg-3 tabular-nums" aria-hidden="true">
      {#each scale.ticks as t (t)}
        <span class="absolute right-0 translate-y-1/2" style:bottom="{(t / scale.max) * 100}%">
          {t}
        </span>
      {/each}
    </div>
    <div class="relative h-40">
      {#each scale.ticks as t (t)}
        <div
          class="absolute inset-x-0 h-px bg-line"
          style:bottom="{(t / scale.max) * 100}%"
          aria-hidden="true"
        ></div>
      {/each}
      <div class="absolute inset-0 flex">
        {#each byLane as d, i (d.day)}
          <a
            href={dayHref(d.day)}
            class="relative flex h-full min-w-0 flex-1 items-end justify-center rounded-chip hover:bg-surface-2/60 focus-visible:outline-offset-0"
            aria-label="{long(d.day)}: {d.total} clips"
            onmouseenter={() => (tip = i)}
            onmouseleave={() => (tip = undefined)}
            onfocus={() => (tip = i)}
            onblur={() => (tip = undefined)}
          >
            <span
              class="flex w-[min(1.5rem,70%)] flex-col-reverse"
              style:height="{(d.total / scale.max) * 100}%"
            >
              {#each d.segments as s, si (s.key)}
                <span
                  class="block shrink-0 {TONE_BG[LANES.find((l) => l.key === s.key)!.tone]} {si ===
                  d.segments.length - 1
                    ? 'rounded-t-chip'
                    : ''} {si > 0 ? 'border-b-2 border-surface-1' : ''}"
                  style:height="{((s.y1 - s.y0) / d.total) * 100}%"
                ></span>
              {/each}
            </span>
            {#if tip === i}
              <span
                role="tooltip"
                class="pointer-events-none absolute bottom-full z-20 mb-1 w-44 rounded-card border border-line-strong bg-surface-2 p-2.5 text-left shadow-e3 {i <
                byLane.length / 2
                  ? 'left-0'
                  : 'right-0'}"
              >
                <span class="block text-meta font-medium">{long(d.day)}</span>
                <span class="block text-meta text-fg-2 tabular-nums">{d.total} clips</span>
                {#each d.segments.toReversed() as s (s.key)}
                  {const lane = $derived(LANES.find((l) => l.key === s.key)!)}
                  <span class="mt-0.5 flex items-center gap-1.5 text-meta text-fg-2 tabular-nums">
                    <span class="size-2 rounded-chip {TONE_BG[lane.tone]}"></span>
                    <span class="flex-1">{lane.label}</span>
                    {s.y1 - s.y0}
                  </span>
                {/each}
              </span>
            {/if}
          </a>
        {/each}
      </div>
    </div>
    <div></div>
    <div class="mt-1 flex text-caption text-fg-3 tabular-nums" aria-hidden="true">
      {#each byLane as d, i (d.day)}
        <span class="min-w-0 flex-1 overflow-visible text-center whitespace-nowrap">
          {i % labelEvery === 0 ? fmt(d.day, { month: 'short', day: 'numeric' }) : ''}
        </span>
      {/each}
    </div>
  </figure>
{/if}
