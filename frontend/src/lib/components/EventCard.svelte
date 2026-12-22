<script lang="ts">
  import { media, type CabinEvent } from '#lib/api/client.js';
  import { CATEGORY, headline } from '#lib/events.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Icon from './ui/Icon.svelte';

  let {
    event,
    note = '',
    withDay = false,
  }: { event: CabinEvent; note?: string; withDay?: boolean } = $props();
  const kind = $derived(CATEGORY[event.category]);
</script>

<a
  href="/events/{event.uuid}"
  class="surface group flex flex-col overflow-hidden hover:border-line-strong hover:bg-surface-2"
>
  <div class="relative aspect-video bg-surface-2">
    {#if event.has_poster}
      <img
        src={media.poster(event.uuid, 480)}
        alt=""
        loading="lazy"
        decoding="async"
        class="size-full object-cover"
      />
    {:else}
      <div class="grid size-full place-items-center text-fg-3">
        <Icon name={event.status === 'pending' ? 'loader-circle' : 'video-off'} size={24} />
      </div>
    {/if}
    {#if event.duration_s}
      <span
        class="absolute right-1.5 bottom-1.5 rounded-chip bg-black/70 px-1.5 text-caption tabular-nums"
      >
        {Math.round(event.duration_s)} s
      </span>
    {/if}
    {#if event.starred}
      <span class="absolute top-1.5 right-1.5 rounded-chip bg-black/70 p-1 text-warn-text">
        <Icon name="star" size={12} />
      </span>
    {/if}
  </div>
  <div class="flex flex-1 flex-col gap-1 p-3">
    <div class="flex items-center justify-between gap-2">
      <span class="chip {kind.chip}"><Icon name={kind.icon} size={12} /> {kind.label}</span>
      <time datetime={event.occurred_at} class="text-meta text-fg-2 tabular-nums">
        {withDay ? house.clock.when(event.occurred_at) : house.clock.time(event.occurred_at)}
      </time>
    </div>
    <p class="text-body font-medium">{headline(event)}</p>
    {#if event.summary}
      <p class="line-clamp-2 text-meta text-fg-2">{event.summary}</p>
    {/if}
    {#if note}<p class="text-meta text-fg-3">{note}</p>{/if}
  </div>
</a>
