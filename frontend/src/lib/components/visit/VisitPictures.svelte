<!--
  The arrival and the departure side by side, each with its time and its clip. When the
  departure was not seen, the last clip that shows the subject stands in for it.
-->
<script lang="ts">
  import { media } from '#lib/api/client.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import type { VisitDetail } from '#lib/visitData.js';
  import Thumb from '../Thumb.svelte';
  import Icon from '../ui/Icon.svelte';

  let { visit }: { visit: VisitDetail } = $props();

  const seenLeaving = $derived(
    visit.departure_reason === 'seen_leaving' || visit.departure_reason === 'manual'
  );
  const last = $derived(visit.clips.findLast((c) => c.shows_subject) ?? visit.clips.at(-1));
  const pictures = $derived([
    {
      key: 'arrival',
      title: 'Arrived',
      at: visit.arrived_at,
      event: visit.arrival_event,
      frame: visit.arrival_frame,
      note: '',
    },
    !visit.departed_at
      ? {
          key: 'now',
          title: 'Still here',
          at: last?.occurred_at ?? null,
          event: last?.uuid ?? null,
          frame: null,
          note: last ? `Last seen ${house.clock.time(last.occurred_at)}` : 'Not seen since',
        }
      : visit.departure_event && seenLeaving
        ? {
            key: 'departure',
            title: 'Left',
            at: visit.departed_at,
            event: visit.departure_event,
            frame: visit.departure_frame,
            note: '',
          }
        : {
            key: 'last',
            title: 'Not seen leaving',
            at: visit.last_seen_at,
            event: last?.uuid ?? visit.departure_event,
            frame: null,
            note: `Last seen ${house.clock.time(visit.last_seen_at)}`,
          },
  ]);
</script>

<div class="grid grid-cols-2 gap-3">
  {#each pictures as p (p.key)}
    <figure class="surface min-w-0 overflow-hidden">
      {#if p.event}
        <a
          href="/events/{p.event}"
          class="group relative block"
          aria-label="{p.title}, play the clip"
        >
          <Thumb
            src={p.frame ? media.frame(p.frame, 800) : media.poster(p.event, 800)}
            icon="film"
            class="aspect-video"
          />
          <span
            class="absolute right-2 bottom-2 grid size-9 place-items-center rounded-full bg-scrim/70 text-on-scrim group-hover:bg-accent-fill"
          >
            <Icon name="play" size={16} />
          </span>
        </a>
      {:else}
        <Thumb icon="video-off" class="aspect-video" />
      {/if}
      <figcaption class="flex flex-wrap items-baseline justify-between gap-x-2 p-2.5 sm:p-3">
        <span class="text-body font-medium">{p.title}</span>
        <span class="text-meta text-fg-2 tabular-nums">
          {p.note || (p.at ? house.clock.time(p.at) : '')}
        </span>
      </figcaption>
    </figure>
  {/each}
</div>
