<!--
  Every clip of the visit's camera during the stay, oldest first. A green edge marks the ones
  that show the subject; quiet ones are dimmed.
-->
<script lang="ts">
  import { media } from '#lib/api/client.js';
  import { things } from '#lib/format.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import type { VisitClip } from '#lib/visitData.js';
  import Thumb from '../Thumb.svelte';

  let { clips, more }: { clips: VisitClip[]; more: boolean } = $props();

  function what(c: VisitClip): string {
    if (c.subjects.length) return c.subjects.join(' and ');
    const seen = things(c.headline_labels);
    return seen ? seen.charAt(0).toUpperCase() + seen.slice(1) : 'Motion only';
  }
</script>

<section aria-labelledby="visit-clips">
  <h2 id="visit-clips" class="mb-2 text-title font-semibold">
    Clips of this visit <span class="text-meta font-normal text-fg-2">{clips.length}</span>
  </h2>
  {#if !clips.length}
    <p class="text-body text-fg-2">No clips were kept for this visit.</p>
  {:else}
    <ul class="flex gap-2 overflow-x-auto pb-2" aria-label="Clips of this visit, oldest first">
      {#each clips as clip (clip.uuid)}
        <li class="shrink-0">
          <a
            href="/events/{clip.uuid}"
            class="block w-40 overflow-hidden rounded-control border-2 {clip.shows_subject
              ? 'border-success-line hover:border-success'
              : 'border-line hover:border-line-strong'} {clip.category === 'quiet'
              ? 'opacity-60 hover:opacity-100'
              : ''}"
          >
            <Thumb
              src={clip.has_poster ? media.poster(clip.uuid, 240) : undefined}
              icon="video-off"
              class="aspect-video"
            />
            <span class="block px-2 pt-1 text-meta text-fg-2 tabular-nums">
              {house.clock.time(clip.occurred_at)}
            </span>
            <span class="block truncate px-2 pb-1 text-meta">{what(clip)}</span>
          </a>
        </li>
      {/each}
    </ul>
    {#if more}
      <p class="text-meta text-fg-2">Only the first {clips.length} clips are shown.</p>
    {/if}
  {/if}
</section>
