<!-- Snow on the ground: one line, and the picture of each morning it lay. -->
<script lang="ts">
  import { house } from '#lib/stores/clock.svelte.js';
  import { snowPictureUrl, type SnowReport } from '#lib/wildlife.js';
  import Thumb from '../Thumb.svelte';
  import Icon from '../ui/Icon.svelte';

  let { report, onolder }: { report: SnowReport; onolder?: () => void } = $props();
</script>

<section class="surface p-4 md:p-5" aria-labelledby="snow">
  <h2 id="snow" class="flex items-center gap-2 text-title font-semibold">
    <Icon name="snowflake" size={16} /> Snow
  </h2>
  <p class="mt-1 text-body {report.on ? 'text-fg-1' : 'text-fg-2'}">{report.line}</p>
  {#if report.items.length}
    <ul class="card-grid mt-3">
      {#each report.items as picture (picture.uuid)}
        <li class="overflow-hidden rounded-card border border-line">
          <a href={snowPictureUrl(picture)} target="_blank" rel="noopener">
            <Thumb src={snowPictureUrl(picture)} icon="image" class="aspect-video" />
            <time datetime={picture.at} class="block p-2 text-meta text-fg-2 tabular-nums">
              {house.clock.when(picture.at)}
              <span class="sr-only">, {picture.camera}, opens the picture</span>
            </time>
          </a>
        </li>
      {/each}
    </ul>
    {#if report.next && onolder}
      <button type="button" class="btn mt-3" onclick={onolder}>Older mornings</button>
    {/if}
  {:else}
    <p class="mt-2 text-meta text-fg-3">
      No morning pictures yet. While the snow alert sees snow, one is kept each morning.
    </p>
  {/if}
</section>
