<!--
  Its habits in plain sentences, and visits per week for twelve weeks (dataviz skill: one series
  so no legend, one axis, recessive grid, bars at most 24 px with 4 px rounded tops, a value on
  hover, a table view).
-->
<script lang="ts">
  import { niceScale } from '#lib/activity.js';
  import { sentences } from '#lib/patterns.js';
  import type { SubjectStats } from '#lib/visitData.js';
  import ErrorState from '../ui/ErrorState.svelte';

  let { stats, error, onretry }: { stats?: SubjectStats; error: string; onretry: () => void } =
    $props();

  const lines = $derived(stats ? sentences(stats) : []);
  const weeks = $derived(stats?.per_week ?? []);
  const scale = $derived(niceScale(Math.max(0, ...weeks.map((w) => w.visits))));
  // Twelve empty weeks say no more than the sentence does.
  const chart = $derived(weeks.some((w) => w.visits));
  let table = $state(false);
  let tip = $state<number>();

  const short = (key: string) =>
    new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' }).format(
      new Date(`${key}T12:00:00Z`)
    );
  const visits = (n: number) => `${n} ${n === 1 ? 'visit' : 'visits'}`;
</script>

<section
  aria-labelledby="patterns"
  class="surface grid gap-4 p-4 {chart ? 'lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]' : ''}"
>
  <div>
    <h2 id="patterns" class="mb-2 text-title font-semibold">Patterns</h2>
    {#if error}
      <ErrorState message={error} {onretry} />
    {:else if !stats}
      <div class="grid gap-2">
        {#each [0, 1, 2] as i (i)}
          <div class="shimmer h-4 w-2/3 rounded-chip bg-surface-2"></div>
        {/each}
      </div>
    {:else if !lines.length}
      <p class="text-body text-fg-2">Patterns show after 3 visits in 12 weeks.</p>
    {:else}
      <ul class="grid gap-1 text-body">
        {#each lines as line (line)}<li>{line}</li>{/each}
      </ul>
    {/if}
  </div>

  {#if chart}
    <div class="min-w-0">
      <div class="mb-2 flex items-center justify-between gap-2">
        <h3 class="text-meta font-medium text-fg-2">Visits per week, last 12 weeks</h3>
        <button type="button" class="btn-sm" aria-pressed={table} onclick={() => (table = !table)}>
          Table
        </button>
      </div>
      {#if table}
        <div class="max-h-60 overflow-auto rounded-control border border-line">
          <table class="w-full text-meta tabular-nums">
            <caption class="sr-only">Visits per week</caption>
            <thead class="sticky top-0 bg-surface-2 text-fg-2">
              <tr>
                <th scope="col" class="p-2 text-left font-medium">Week of</th>
                <th scope="col" class="p-2 text-right font-medium">Visits</th>
              </tr>
            </thead>
            <tbody>
              {#each weeks.toReversed() as w (w.week_start)}
                <tr class="border-t border-line">
                  <th scope="row" class="p-2 text-left font-normal">{short(w.week_start)}</th>
                  <td class="p-2 text-right {w.visits ? '' : 'text-fg-3'}">{w.visits}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {:else}
        <figure class="grid grid-cols-[1.25rem_minmax(0,1fr)] gap-x-2" aria-label="Visits per week">
          <div class="relative h-28 text-caption text-fg-3 tabular-nums" aria-hidden="true">
            {#each scale.ticks as t (t)}
              <span
                class="absolute right-0 translate-y-1/2"
                style:bottom="{(t / scale.max) * 100}%"
              >
                {t}
              </span>
            {/each}
          </div>
          <div class="relative h-28">
            {#each scale.ticks as t (t)}
              <div
                class="absolute inset-x-0 h-px bg-line"
                style:bottom="{(t / scale.max) * 100}%"
                aria-hidden="true"
              ></div>
            {/each}
            <ul class="absolute inset-0 flex gap-0.5">
              {#each weeks as w, i (w.week_start)}
                <li
                  class="relative flex h-full min-w-0 flex-1 items-end justify-center"
                  aria-label="Week of {short(w.week_start)}: {visits(w.visits)}"
                  onmouseenter={() => (tip = i)}
                  onmouseleave={() => (tip = undefined)}
                >
                  <span
                    class="block w-[min(1.5rem,70%)] rounded-t-chip bg-series-3"
                    style:height="{(w.visits / scale.max) * 100}%"
                  ></span>
                  {#if tip === i}
                    <span
                      role="tooltip"
                      class="pointer-events-none absolute bottom-full z-20 mb-1 rounded-card border border-line-strong bg-surface-2 px-2 py-1 text-meta whitespace-nowrap shadow-e3 tabular-nums {i <
                      weeks.length / 2
                        ? 'left-0'
                        : 'right-0'}"
                    >
                      Week of {short(w.week_start)}: {visits(w.visits)}
                    </span>
                  {/if}
                </li>
              {/each}
            </ul>
          </div>
          <div></div>
          <div
            class="mt-1 flex justify-between text-caption text-fg-3 tabular-nums"
            aria-hidden="true"
          >
            <span>{weeks[0] ? short(weeks[0].week_start) : ''}</span>
            <span>This week</span>
          </div>
        </figure>
      {/if}
    </div>
  {/if}
</section>
