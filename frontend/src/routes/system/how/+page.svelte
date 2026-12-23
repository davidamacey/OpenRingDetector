<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import StageCard from '#lib/components/how/StageCard.svelte';
  import TimeBars from '#lib/components/how/TimeBars.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { ago } from '#lib/format.js';
  import { stageBars } from '#lib/how.js';
  import { Resource } from '#lib/resource.svelte.js';

  const pipeline = new Resource(() => unwrap(api.GET('/api/pipeline')));
  $effect(() => pipeline.poll(60));
  const p = $derived(pipeline.data);
  const bars = $derived(p ? stageBars(p.stages) : []);
  const clips = $derived(Math.max(0, ...(p?.stages ?? []).map((s) => s.timing?.clips ?? 0)));
</script>

<PageShell title="How it works">
  <a
    href="/system"
    class="mb-1 inline-flex min-h-8 items-center gap-1 text-body text-fg-2 hover:text-fg-1 max-md:min-h-11 pointer-coarse:min-h-11 md:mb-2"
  >
    <Icon name="arrow-left" size={14} /> Setup
  </a>
  <PageHeader
    title="How it works"
    description="What the monitor does to every clip, in order. Read from the running code, its settings and the monitor's own reports, so it changes when they do."
  />
  {#if pipeline.error}
    <div class="mb-4"><ErrorState message={pipeline.error} onretry={pipeline.load} /></div>
  {/if}
  {#if !p}
    {#if !pipeline.error}<Skeleton shape="rows" count={8} />{/if}
  {:else}
    <div class="grid gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <ol aria-label="Stages, in order">
        {#each p.stages as stage, i (stage.key)}<StageCard {stage} n={i + 1} />{/each}
      </ol>

      <aside class="grid content-start gap-4 self-start max-lg:order-first lg:sticky lg:top-6">
        <section class="surface p-4" aria-labelledby="limits">
          <h2 id="limits" class="mb-2 text-title font-semibold">What it can and cannot do</h2>
          <ul class="grid gap-2 text-body">
            {#each p.limits as limit (limit.text)}
              <li class="flex gap-2">
                <span class={limit.can ? 'text-success' : 'text-fg-3'}>
                  <Icon name={limit.can ? 'circle-check' : 'minus'} size={16} class="mt-0.5" />
                  <span class="sr-only">{limit.can ? 'Can' : 'Cannot'}</span>
                </span>
                <span class={limit.can ? '' : 'text-fg-2'}>{limit.text}</span>
              </li>
            {/each}
          </ul>
        </section>

        <section class="surface p-4" aria-labelledby="time">
          <h2 id="time" class="mb-1 text-title font-semibold">Time per clip</h2>
          {#if bars.length}
            <p class="mb-3 text-meta text-fg-2">
              Median of the last {clips}
              {clips === 1 ? 'clip' : 'clips'}; the tick marks where the slowest tenth begins.
            </p>
            <TimeBars {bars} label="Median time per stage" />
            {#if p.timings_at}
              <p class="mt-3 text-meta text-fg-3">Updated {ago(p.timings_at)}</p>
            {/if}
          {:else}
            <p class="text-body text-fg-2">
              Not timed yet. The monitor times each stage from the next clip it analyses.
            </p>
          {/if}
        </section>
        {#if !p.devices_at}
          <p class="px-1 text-meta text-fg-3">
            The monitor has not reported yet where its models run.
          </p>
        {/if}
      </aside>
    </div>
  {/if}
</PageShell>
