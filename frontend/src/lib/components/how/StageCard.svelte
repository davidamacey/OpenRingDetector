<!-- One stage of the monitor: what it does, with which model, where it runs, and its settings. -->
<script lang="ts">
  import type { Stage } from '#lib/api/client.js';
  import { bytes, duration } from '#lib/format.js';
  import { deviceChip } from '#lib/how.js';

  let { stage, n }: { stage: Stage; n: number } = $props();
</script>

<li
  class="relative grid grid-cols-[1.5rem_minmax(0,1fr)] gap-2 pb-4 last:pb-0 sm:grid-cols-[2rem_minmax(0,1fr)] sm:gap-4"
>
  <!-- The rail joins the steps; it stops at the last one. -->
  <span
    class="absolute top-9 bottom-0 left-3 w-px sm:left-4 bg-line-strong in-[li:last-child]:hidden"
    aria-hidden="true"
  ></span>
  <span
    class="relative mt-3 grid size-6 place-items-center rounded-full border text-caption sm:size-8 sm:text-meta font-semibold tabular-nums {stage.on
      ? 'border-accent-line bg-accent-soft text-accent-text'
      : 'border-line-strong bg-surface-2 text-fg-3'}"
    aria-hidden="true"
  >
    {n}
  </span>
  <article class="surface p-4 {stage.on ? '' : 'opacity-80'}" aria-labelledby="stage-{stage.key}">
    <header class="flex flex-wrap items-baseline gap-x-3 gap-y-1">
      <h2 id="stage-{stage.key}" class="text-title font-semibold">{stage.title}</h2>
      {#if !stage.on}<span class="chip">Off</span>{/if}
      {#if stage.timing}
        <p class="text-meta text-fg-2 tabular-nums sm:ml-auto">
          Median {duration(stage.timing.median_ms)}, 9 in 10 under {duration(stage.timing.p90_ms)}
        </p>
      {/if}
    </header>
    <p class="mt-1 max-w-prose text-body text-fg-2">{stage.does}</p>

    {#if stage.models.length}
      <ul class="mt-3 grid gap-2" aria-label="Models">
        {#each stage.models as model (model.role + model.name)}
          {const where = $derived(
            stage.on ? deviceChip(model.device) : { label: 'Not used', chip: '' }
          )}
          <li
            class="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-control border border-line bg-surface-0 px-3 py-2"
          >
            <div class="min-w-0 flex-1">
              <p class="text-body font-medium">{model.name}</p>
              <p class="text-meta text-fg-2">{model.role}</p>
              {#if model.file}
                <p class="font-mono text-caption text-fg-3">
                  <span class="break-all">{model.file}</span>{#if model.size_bytes}<span
                      class="whitespace-nowrap"
                    >
                      , {bytes(model.size_bytes)}
                    </span>{/if}
                </p>
              {/if}
            </div>
            <span
              class="chip {where.chip} {model.device || !stage.on ? '' : 'italic'}"
              title="Where it runs"
            >
              {where.label}
            </span>
          </li>
        {/each}
      </ul>
    {/if}

    {#if stage.settings.length}
      <dl class="mt-3 grid max-w-xl grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1.5 text-body">
        {#each stage.settings as s (s.key + s.label)}
          <dt class="min-w-0 text-fg-2">
            {s.label}
            <span class="block font-mono text-caption break-all text-fg-3">{s.key}</span>
          </dt>
          <dd class="max-w-48 text-right font-mono text-control break-words">{s.value}</dd>
        {/each}
      </dl>
    {/if}

    {#if stage.facts.length}
      <ul class="mt-3 grid list-disc gap-1 pl-4 text-meta text-fg-2 marker:text-fg-3">
        {#each stage.facts as fact (fact)}<li>{fact}</li>{/each}
      </ul>
    {/if}
  </article>
</li>
