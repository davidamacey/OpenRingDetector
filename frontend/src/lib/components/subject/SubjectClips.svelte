<!-- The newest clips it is in, each one press from the clip itself. -->
<script lang="ts">
  import { api, media, unwrap } from '#lib/api/client.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Thumb from '../Thumb.svelte';
  import ErrorState from '../ui/ErrorState.svelte';

  let { subject }: { subject: string } = $props();

  const clips = $derived.by(() => {
    const query = { subject, limit: 12 };
    return new Resource(() => unwrap(api.GET('/api/events', { params: { query } })));
  });
  $effect(() => {
    void clips.load();
  });
</script>

<section aria-labelledby="clips">
  <div class="mb-2 flex items-baseline justify-between gap-3">
    <h2 id="clips" class="text-title font-semibold">Recent clips</h2>
    {#if clips.data?.items.length}
      <a class="text-meta text-fg-2 hover:text-fg-1" href="/timeline?subject={subject}">
        All clips
      </a>
    {/if}
  </div>
  {#if clips.error}
    <ErrorState message={clips.error} onretry={clips.load} />
  {:else if clips.data && !clips.data.items.length}
    <p class="text-body text-fg-2">No clips with it yet.</p>
  {:else}
    <ul class="flex gap-2 overflow-x-auto pb-2" aria-label="Recent clips">
      {#each clips.data?.items ?? [] as clip (clip.uuid)}
        <li class="shrink-0">
          <a
            href="/events/{clip.uuid}"
            class="block w-40 overflow-hidden rounded-control border border-line hover:border-line-strong"
          >
            <Thumb
              src={clip.has_poster ? media.poster(clip.uuid, 240) : undefined}
              icon="video-off"
              class="aspect-video"
            />
            <span class="block px-2 py-1 text-meta text-fg-2 tabular-nums">
              {house.clock.when(clip.occurred_at)}
            </span>
          </a>
        </li>
      {:else}
        {#each [0, 1, 2, 3] as i (i)}
          <li class="aspect-video w-40 shrink-0 animate-pulse rounded-control bg-surface-2"></li>
        {/each}
      {/each}
    </ul>
  {/if}
</section>
