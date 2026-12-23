<!--
  Matches the monitor is not sure of, one question each. An answer is an example it learns from,
  so the list gets shorter and the matching surer. Hidden when there is nothing to ask.
-->
<script lang="ts">
  import { api, media, unwrap, type ReviewItem } from '#lib/api/client.js';
  import { reviewQuestion } from '#lib/known.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { teach } from '#lib/teach.js';
  import Thumb from './Thumb.svelte';
  import ErrorState from './ui/ErrorState.svelte';
  import Icon from './ui/Icon.svelte';

  let { onanswered }: { onanswered: () => void } = $props();

  const list = new Pager<ReviewItem>(
    (cursor, limit) => unwrap(api.GET('/api/review', { params: { query: { cursor, limit } } })),
    6
  );
  $effect(() => {
    void list.load();
  });
  // A page can hold no question and still have older clips behind it.
  $effect(() => {
    if (list.items && !list.items.length && list.next && !list.error) void list.loadMore();
  });

  let busy = $state(false);

  async function answer(item: ReviewItem, positive: boolean) {
    busy = true;
    const subject = { uuid: item.subject_uuid, name: item.subject };
    if (await teach(subject, item.uuid, positive)) {
      // What was learned changes the other scores too, so the list is read again.
      await list.load();
      onanswered();
    }
    busy = false;
  }
</script>

{#if list.error}
  <div class="mb-6"><ErrorState message={list.error} onretry={list.retry} /></div>
{/if}
{#if list.items?.length}
  <section class="mb-6" aria-labelledby="review">
    <h2 id="review" class="text-title font-semibold">To check</h2>
    <p class="mb-2 text-meta text-fg-2">The monitor is not sure of these. Each answer helps it.</p>
    <ul class="card-grid">
      {#each list.items as item (`${item.uuid}-${item.subject_uuid}`)}
        <li class="surface flex items-start gap-3 p-3">
          <a
            href="/events/{item.event}"
            class="shrink-0 rounded-control"
            aria-label="Open the clip"
          >
            <Thumb src={media.crop(item.uuid)} icon="car" whole class="h-20 w-28 rounded-control" />
          </a>
          <div class="grid min-w-0 flex-1 gap-2">
            <div>
              <p class="text-body font-medium">{reviewQuestion(item.subject)}</p>
              <p class="text-meta text-fg-2">{house.clock.when(item.at)}</p>
            </div>
            <div class="flex flex-wrap gap-2">
              <button
                type="button"
                class="btn-sm"
                disabled={busy}
                onclick={() => answer(item, true)}
              >
                <Icon name="check" size={14} /> Yes
              </button>
              <button
                type="button"
                class="btn-sm"
                disabled={busy}
                onclick={() => answer(item, false)}
              >
                <Icon name="x" size={14} /> No
              </button>
            </div>
          </div>
        </li>
      {/each}
    </ul>
    {#if list.next}
      <div class="pt-3">
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          More to check
        </button>
      </div>
    {/if}
  </section>
{/if}
