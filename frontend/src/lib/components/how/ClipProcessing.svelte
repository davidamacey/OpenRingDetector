<!-- How one clip was analysed: what was found, how sure, against which threshold, how long. -->
<script lang="ts">
  import type { Processing } from '#lib/api/client.js';
  import { duration } from '#lib/format.js';
  import { analysisMs, clipBars } from '#lib/how.js';
  import Icon from '../ui/Icon.svelte';
  import TimeBars from './TimeBars.svelte';

  let { processing: p }: { processing: Processing } = $props();
  const pct = (score: number) => `${Math.round(score * 100)}%`;
</script>

<details class="surface group">
  <summary
    class="flex cursor-pointer list-none items-center gap-2 p-4 pointer-coarse:min-h-11 [&::-webkit-details-marker]:hidden"
  >
    <Icon name="scan-search" size={16} class="text-fg-2" />
    <h2 class="flex-1 text-title font-semibold">How this clip was analysed</h2>
    <Icon
      name="chevron-right"
      size={16}
      class="text-fg-3 transition-transform group-open:rotate-90"
    />
  </summary>
  <div class="grid gap-4 border-t border-line p-4 text-body">
    <p>
      {p.frames}
      {p.frames === 1 ? 'picture' : 'frames'} analysed{#if p.stages.length}, in {duration(
          analysisMs(p.stages)
        )}{/if}.
    </p>

    {#if p.stages.length}
      <section aria-labelledby="clip-times">
        <h3 id="clip-times" class="mb-2 text-meta font-semibold text-fg-2">Time per stage</h3>
        <TimeBars bars={clipBars(p.stages)} label="Time per stage" />
      </section>
    {:else}
      <p class="text-meta text-fg-3">
        Analysed before the monitor timed its stages, so no times are kept for it.
      </p>
    {/if}

    <section aria-labelledby="clip-found">
      <h3 id="clip-found" class="mb-1 text-meta font-semibold text-fg-2">Found</h3>
      {#if p.found.length}
        <table class="w-full text-left">
          <thead class="text-caption text-fg-3">
            <tr>
              <th class="pb-1 font-normal">What</th>
              <th class="pb-1 font-normal">Boxes</th>
              <th class="pb-1 text-right font-normal">Highest confidence</th>
            </tr>
          </thead>
          <tbody>
            {#each p.found as f (f.label)}
              <tr class="border-b border-line last:border-0">
                <td class="py-1 capitalize">{f.label}</td>
                <td class="py-1 text-fg-2 tabular-nums">
                  {f.boxes}
                  {f.boxes === 1 ? 'box' : 'boxes'}
                </td>
                <td class="py-1 text-right tabular-nums" title="The detector's highest confidence">
                  {pct(f.best_score)}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      {:else}
        <p class="text-fg-2">Nothing above the confidence threshold.</p>
      {/if}
    </section>

    {#if p.matches.length}
      <section aria-labelledby="clip-matches">
        <h3 id="clip-matches" class="mb-2 text-meta font-semibold text-fg-2">Recognised</h3>
        <ul class="grid gap-3">
          {#each p.matches as m (m.subject)}
            <li>
              <p class="flex justify-between gap-2">
                <span class="font-medium">{m.subject}</span>
                <span class="tabular-nums">{m.by_plate ? 'By its plate' : m.score.toFixed(2)}</span>
              </p>
              {#if !m.by_plate}
                <div class="relative mt-1 h-2 rounded-chip bg-surface-3" aria-hidden="true">
                  <span
                    class="absolute inset-y-0 left-0 rounded-chip bg-series-1"
                    style="width:{Math.min(m.score, 1) * 100}%"
                  ></span>
                  {#each [m.threshold, m.sure] as mark, i (i)}
                    {#if mark !== null}
                      <span
                        class="absolute -inset-y-0.5 w-0.5 rounded-chip bg-fg-1"
                        style="left:calc({mark * 100}% - 1px)"
                      ></span>
                    {/if}
                  {/each}
                </div>
              {/if}
              <p class="mt-1 text-meta text-fg-2">
                A frame matches from {m.threshold.toFixed(2)}{#if m.sure !== null}, and one frame of
                  the clip must reach {m.sure.toFixed(2)}{/if}.
              </p>
            </li>
          {/each}
        </ul>
      </section>
    {/if}

    <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
      {#if p.people}
        <dt class="text-fg-2">Faces</dt>
        <dd>Found in {p.faces} of {p.people} person {p.people === 1 ? 'box' : 'boxes'}</dd>
      {/if}
      <dt class="text-fg-2">Plates</dt>
      <dd>
        {#if p.plates.length}
          <span class="font-mono">{p.plates.join(', ')}</span>
        {:else if p.plates_tried}
          None readable on {p.plates_tried} vehicle {p.plates_tried === 1 ? 'box' : 'boxes'}
        {:else if p.plates_tried === 0}
          No vehicle to read
        {:else}
          None read
        {/if}
      </dd>
      <dt class="text-fg-2">Description</dt>
      <dd class="break-words">{p.written_by ?? 'None written'}</dd>
    </dl>

    {#if !p.thresholds_then}
      <p class="text-meta text-fg-3">
        The thresholds are today's: this clip was analysed before they were kept with it.
      </p>
    {/if}
    <a
      href="/system/how"
      class="flex min-h-8 w-fit items-center gap-1 text-accent-text hover:underline pointer-coarse:min-h-11"
    >
      How the monitor works <Icon name="chevron-right" size={14} />
    </a>
  </div>
</details>
