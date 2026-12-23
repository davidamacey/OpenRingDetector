<!--
  Vehicles seen in the last 30 days that nobody named, alike ones grouped; one tap names one.
  Hidden when there are none or the list cannot be read: it is a shortcut, not a page.
-->
<script lang="ts">
  import { api, media, unwrap } from '#lib/api/client.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import NameNew from './NameNew.svelte';
  import Thumb from './Thumb.svelte';

  let { onnamed }: { onnamed: () => void } = $props();

  const seen = new Resource(() =>
    unwrap(
      api.GET('/api/detections/unnamed', { params: { query: { kind: 'vehicle', limit: 12 } } })
    )
  );
  $effect(() => {
    void seen.load();
  });
  $effect(() => {
    if (seen.error) console.warn('Seen lately:', seen.error);
  });
  let naming = $state<string>();
</script>

{#if !seen.data && !seen.error}
  <div class="mb-6 flex gap-2 overflow-hidden" role="status" aria-label="Loading">
    {#each [0, 1, 2, 3] as i (i)}
      <div class="shimmer aspect-video w-36 shrink-0 rounded-control bg-surface-2"></div>
    {/each}
  </div>
{:else if seen.data?.length}
  <section class="mb-6" aria-labelledby="seen-lately">
    <h2 id="seen-lately" class="text-title font-semibold">Seen lately, not named</h2>
    <p class="mb-2 text-meta text-fg-2">Name one to be told when it comes and goes.</p>
    <ul class="flex gap-2 overflow-x-auto pb-2">
      {#each seen.data as s (s.detection)}
        <li class="shrink-0">
          <button
            type="button"
            class="block w-36 overflow-hidden rounded-control border border-line text-left hover:border-accent"
            aria-label="Name this {s.label}, seen {s.times_seen} times, last {house.clock.when(
              s.at
            )}"
            onclick={() => (naming = s.detection)}
          >
            <Thumb src={media.crop(s.detection)} icon="car" whole class="aspect-video" />
            <span class="block px-2 pt-1 text-meta font-medium">
              {s.label.charAt(0).toUpperCase() + s.label.slice(1)}
            </span>
            <span class="block px-2 pb-1 text-meta text-fg-2 tabular-nums">
              {s.times_seen === 1 ? 'Once' : `${s.times_seen} times`}, {house.clock.date(s.at)}
            </span>
          </button>
        </li>
      {/each}
    </ul>
  </section>
{/if}

{#if naming}
  <NameNew
    detection={{ uuid: naming, teachable: 'vehicle' }}
    onclose={() => (naming = undefined)}
    onnamed={() => {
      naming = undefined;
      void seen.load();
      onnamed();
    }}
  />
{/if}
