<!-- Stage times as one series of bars on a shared scale; the numbers are written beside them. -->
<script lang="ts">
  import { duration } from '#lib/format.js';
  import type { Bar } from '#lib/how.js';

  let { bars, label }: { bars: Bar[]; label: string } = $props();
</script>

<ul class="grid gap-2" aria-label={label}>
  {#each bars as bar (bar.key)}
    <li
      class="grid grid-cols-[9rem_minmax(0,1fr)_3.5rem] items-center gap-3"
      title={bar.slowMs === undefined
        ? `${bar.title}: ${duration(bar.ms)}`
        : `${bar.title}: median ${duration(bar.ms)}, 9 in 10 clips under ${duration(bar.slowMs)}`}
    >
      <span class="truncate text-meta text-fg-2">{bar.title}</span>
      <span class="relative h-2 rounded-chip bg-surface-3" aria-hidden="true">
        <span
          class="absolute inset-y-0 left-0 min-w-1 rounded-chip bg-series-1"
          style="width:{bar.share * 100}%"
        ></span>
        {#if bar.slow !== undefined}
          <span
            class="absolute -inset-y-0.5 w-0.5 rounded-chip bg-fg-3"
            style="left:calc({bar.slow * 100}% - 1px)"
          ></span>
        {/if}
      </span>
      <span class="text-right text-meta tabular-nums">{duration(bar.ms)}</span>
    </li>
  {/each}
</ul>
