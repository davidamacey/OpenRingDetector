<!-- The clips of a day as compact rows, oldest first; runs of quiet clips fold into one row. -->
<script lang="ts">
  import { media } from '#lib/api/client.js';
  import type { Mark } from '#lib/activityData.js';
  import { CATEGORY, foldQuiet, quietRun } from '#lib/events.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Thumb from '../Thumb.svelte';
  import Icon from '../ui/Icon.svelte';

  let { marks }: { marks: Mark[] } = $props();

  const rows = $derived(foldQuiet(marks, (m) => m.category === 'quiet' && !m.alert));
  let open = $state<string[]>([]);

  const badge = (m: Mark) =>
    m.category === 'quiet' && m.alert
      ? { label: 'Alert', icon: 'bell' as const, chip: 'chip-accent' }
      : CATEGORY[m.category];
</script>

{#snippet row(m: Mark)}
  {const kind = $derived(badge(m))}
  <li>
    <a
      href="/events/{m.uuid}"
      class="flex items-center gap-3 p-2 hover:bg-surface-2 focus-visible:-outline-offset-2 md:p-2.5"
    >
      <Thumb
        src={m.has_poster ? media.poster(m.uuid, 320) : undefined}
        icon="video-off"
        class="aspect-video w-24 shrink-0 rounded-control md:w-32"
      />
      <div class="grid min-w-0 flex-1 gap-0.5">
        <div class="flex flex-wrap items-center gap-x-2 gap-y-1">
          <time datetime={m.at} class="text-meta font-medium text-fg-1 tabular-nums">
            {house.clock.time(m.at)}
          </time>
          <span class="chip {kind.chip}"><Icon name={kind.icon} size={12} /> {kind.label}</span>
        </div>
        <p class="truncate text-body font-medium">{m.headline}</p>
        {#if m.summary}<p class="line-clamp-1 text-meta text-fg-2">{m.summary}</p>{/if}
      </div>
      <Icon name="chevron-right" size={16} class="shrink-0 text-fg-3" />
    </a>
  </li>
{/snippet}

<ul class="surface divide-y divide-line overflow-hidden">
  {#each rows as r (r.kind === 'clip' ? r.event.uuid : `q-${r.events[0].uuid}`)}
    {#if r.kind === 'clip'}
      {@render row(r.event)}
    {:else}
      {const key = $derived(r.events[0].uuid)}
      {#if open.includes(key)}
        {#each r.events as m (m.uuid)}{@render row(m)}{/each}
      {:else}
        <li>
          <button
            type="button"
            class="flex w-full items-center gap-3 p-2 text-left text-meta text-fg-2 hover:bg-surface-2 focus-visible:-outline-offset-2 max-md:min-h-11 md:px-2.5"
            aria-expanded="false"
            onclick={() => (open = [...open, key])}
          >
            <span class="grid w-24 shrink-0 place-items-center text-fg-3 md:w-32">
              <Icon name="minus" size={16} />
            </span>
            <span class="flex-1">
              {quietRun(
                r.events.length,
                house.clock.time(r.events[0].at),
                house.clock.time(r.events.at(-1)!.at)
              )}
            </span>
            <Icon name="chevron-right" size={16} class="shrink-0 rotate-90 text-fg-3" />
          </button>
        </li>
      {/if}
    {/if}
  {/each}
</ul>
