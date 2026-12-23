<!--
  When it came, week by week, like a video scrubber: eight weeks of days, newest on top, each day
  a lane from 6 AM to 10 PM with its stays as bands; or six months, one square a day.
-->
<script lang="ts">
  import type { Visit } from '#lib/api/client.js';
  import { historyGrid } from '#lib/patterns.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import ErrorState from '../ui/ErrorState.svelte';
  import Segmented from '../ui/Segmented.svelte';

  let {
    name,
    last,
    visits,
    error,
    onretry,
  }: {
    name: string;
    /** When it was last seen, if ever. */
    last: string | null;
    visits?: Visit[];
    error: string;
    onretry: () => void;
  } = $props();

  let range = $state('8');
  const today = $derived(house.clock.dayKey(new Date()));
  const grid = $derived(historyGrid(visits ?? [], house.clock, Number(range), today));
  const byUuid = $derived(new Map((visits ?? []).map((v) => [v.uuid, v])));
  const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  // Noon and 6 PM as shares of the 6 AM to 10 PM lane.
  const GUIDES = [0.375, 0.75];

  const short = (key: string) =>
    new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' }).format(
      new Date(`${key}T12:00:00Z`)
    );
  function describe(uuid: string): string {
    const v = byUuid.get(uuid);
    if (!v) return '';
    const end = v.departed_at ? house.clock.until(v.arrived_at, v.departed_at) : 'now';
    return `${house.clock.when(v.arrived_at)} to ${end}`;
  }
</script>

<section aria-labelledby="history">
  <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
    <div>
      <h2 id="history" class="text-title font-semibold">When it came</h2>
      <p class="text-meta text-fg-2">
        {range === '8'
          ? 'Each day from 6 AM to 10 PM; open a stay to see it.'
          : 'A filled day had a visit.'}
      </p>
    </div>
    <Segmented
      label="Range"
      options={[
        { value: '8', label: '8 weeks' },
        { value: '26', label: '6 months' },
      ]}
      value={range}
      onchange={(value) => (range = value)}
    />
  </div>

  {#if error}
    <ErrorState message={error} {onretry} />
  {:else if visits && !visits.length}
    <p class="surface p-4 text-body text-fg-2">
      {last
        ? `No visits in the last six months; ${name} was last seen ${house.clock.when(last)}.`
        : `No visits yet. A visit starts the next time ${name} arrives.`}
    </p>
  {:else if range === '8'}
    <div
      class="surface grid grid-cols-[3rem_repeat(7,minmax(0,1fr))] gap-x-1 gap-y-1.5 p-3 sm:gap-x-1.5 sm:p-4"
      role="group"
      aria-label="Visits of the last eight weeks"
    >
      <span></span>
      {#each DAYS as d (d)}
        <span class="text-center text-caption text-fg-3">
          <span class="sm:hidden">{d.charAt(0)}</span><span class="max-sm:hidden">{d}</span>
        </span>
      {/each}
      {#each grid as row (row.week)}
        <span class="self-center text-caption text-fg-3 tabular-nums">{short(row.week)}</span>
        {#each row.days as cell (cell.day)}
          {const one = $derived(cell.bands.length === 1 ? cell.bands[0] : undefined)}
          <svelte:element
            this={one ? 'a' : 'div'}
            href={one ? `/visits/${one.uuid}` : undefined}
            title={one ? describe(one.uuid) : undefined}
            aria-label={one ? `Visit, ${describe(one.uuid)}` : undefined}
            class="relative h-7 overflow-hidden rounded-control pointer-coarse:h-11 {cell.future
              ? 'bg-surface-2/40'
              : 'bg-surface-2'} {one ? 'hover:ring-1 hover:ring-series-3' : ''}"
          >
            {#if !visits}
              <span class="shimmer absolute inset-0"></span>
            {/if}
            {#each GUIDES as g (g)}
              <span class="absolute inset-y-1 w-px bg-line" style:left="{g * 100}%"></span>
            {/each}
            {#each cell.bands as band (band.uuid)}
              {#if one}
                <span
                  class="absolute top-1/2 h-3 min-w-1 -translate-y-1/2 rounded-full bg-series-3"
                  style:left="min({band.left * 100}%, calc(100% - 0.25rem))"
                  style:width="{band.width * 100}%"
                ></span>
              {:else}
                <a
                  href="/visits/{band.uuid}"
                  title={describe(band.uuid)}
                  aria-label="Visit, {describe(band.uuid)}"
                  class="absolute top-1/2 h-3 min-w-1 -translate-y-1/2 rounded-full bg-series-3 hover:ring-1 hover:ring-fg-1"
                  style:left="min({band.left * 100}%, calc(100% - 0.25rem))"
                  style:width="{band.width * 100}%"
                ></a>
              {/if}
            {/each}
          </svelte:element>
        {/each}
      {/each}
    </div>
  {:else}
    <div class="surface overflow-x-auto p-3 sm:p-4">
      <div
        class="grid w-max grid-flow-col grid-cols-[auto] grid-rows-[repeat(7,auto)] gap-1"
        role="group"
        aria-label="Days with a visit in the last six months"
      >
        {#each grid.toReversed() as row (row.week)}
          {#each row.days as cell (cell.day)}
            {const first = $derived(cell.bands[0])}
            {#if first}
              <a
                href="/visits/{first.uuid}"
                title={describe(first.uuid)}
                aria-label="Visit, {describe(first.uuid)}"
                class="size-3.5 rounded-chip bg-series-3 hover:ring-1 hover:ring-fg-1 pointer-coarse:size-5"
              ></a>
            {:else}
              <span
                class="size-3.5 rounded-chip pointer-coarse:size-5 {cell.future
                  ? 'bg-transparent'
                  : 'bg-surface-2'} {visits ? '' : 'shimmer'}"
              ></span>
            {/if}
          {/each}
        {/each}
      </div>
    </div>
  {/if}
</section>
