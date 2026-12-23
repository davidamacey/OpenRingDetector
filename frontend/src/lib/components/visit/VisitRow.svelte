<!-- One visit in a list; the whole row opens the Visit page, the actions stay their own. -->
<script lang="ts">
  import { media, type Visit } from '#lib/api/client.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { departureClip, timesLine, visitState } from '#lib/visit.js';
  import Thumb from '../Thumb.svelte';
  import Icon from '../ui/Icon.svelte';
  import VisitActions from '../VisitActions.svelte';

  let { visit, onchange }: { visit: Visit; onchange: (visit: Visit) => void } = $props();
  const status = $derived(visitState(visit, house.clock));
  const left = $derived(departureClip(visit));
</script>

<li
  class="relative grid grid-cols-[7rem_minmax(0,1fr)_auto] items-center gap-3 p-3 hover:bg-surface-2/60 sm:grid-cols-[12rem_minmax(0,1fr)_auto_auto]"
>
  <!-- Arrival, then departure. -->
  <div class="grid grid-cols-2 gap-1">
    <Thumb
      src={visit.arrival_event ? media.poster(visit.arrival_event, 240) : undefined}
      alt="Arrival"
      icon="film"
      class="aspect-video rounded-control"
    />
    <Thumb
      src={left ? media.poster(left, 240) : undefined}
      alt="Departure"
      icon={visit.departed_at ? 'video-off' : 'film'}
      class="aspect-video rounded-control"
    />
  </div>
  <div class="min-w-0">
    <p class="flex flex-wrap items-center gap-x-2 gap-y-1 text-body font-medium">
      <a
        href="/visits/{visit.uuid}"
        class="after:absolute after:inset-0 after:content-[''] focus-visible:outline-none focus-visible:after:rounded-card focus-visible:after:outline-2 focus-visible:after:outline-accent"
      >
        {visit.subject}
      </a>
      <span class="chip {status.chip}">
        {#if status.key === 'paid'}<Icon name="check" size={12} />{/if}
        {status.label}
      </span>
    </p>
    <p class="mt-0.5 text-meta text-fg-2 tabular-nums">{timesLine(visit, house.clock)}</p>
    {#if visit.notes_preview}
      <p class="mt-0.5 truncate text-meta text-fg-3">{visit.notes_preview}</p>
    {/if}
    {#if visit.summary}
      <p class="mt-0.5 line-clamp-3 text-meta text-fg-2">{visit.summary}</p>
    {/if}
  </div>
  <div
    class="relative z-[1] flex flex-wrap items-center gap-2 empty:hidden max-sm:col-span-full max-sm:row-start-2"
  >
    <VisitActions {visit} {onchange} />
  </div>
  <Icon name="chevron-right" size={16} class="text-fg-3 max-sm:col-start-3 max-sm:row-start-1" />
</li>
