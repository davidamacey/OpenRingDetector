<!-- One month's wild animals, each with the pictures of its best clips. -->
<script lang="ts">
  import { house } from '#lib/stores/clock.svelte.js';
  import {
    monthSummary,
    monthTitle,
    shotPicture,
    speciesName,
    type WildlifeMonth,
  } from '#lib/wildlife.js';
  import Thumb from '../Thumb.svelte';

  let { month }: { month: WildlifeMonth } = $props();
  const count = (n: number) => `${n} ${n === 1 ? 'clip' : 'clips'}`;
</script>

<section class="surface p-4 md:p-5" aria-labelledby="month-{month.month}">
  <h2 id="month-{month.month}" class="text-title font-semibold">{monthTitle(month.month)}</h2>
  <p class="text-meta text-fg-2 tabular-nums">{monthSummary(month)}</p>
  {#each month.species as species (species.label)}
    <h3 class="mt-4 mb-2 text-body font-medium">
      {speciesName(species.label)}
      <span class="text-meta font-normal text-fg-3 tabular-nums">
        {count(species.clips)}
      </span>
    </h3>
    <ul class="card-grid">
      {#each species.best as shot (shot.event)}
        <li>
          <a
            href="/events/{shot.event}"
            class="block overflow-hidden rounded-card border border-line hover:border-line-strong"
          >
            <Thumb src={shotPicture(shot)} icon="paw-print" class="aspect-video" />
            <time datetime={shot.at} class="block p-2 text-meta text-fg-2 tabular-nums">
              {house.clock.when(shot.at)}
            </time>
          </a>
        </li>
      {/each}
    </ul>
  {/each}
</section>
