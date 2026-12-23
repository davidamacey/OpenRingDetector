<!-- Plain notes on a visit, saved as they are typed and on leaving the field. -->
<script lang="ts">
  import { untrack } from 'svelte';
  import { api, unwrap } from '#lib/api/client.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { NotesDraft } from '#lib/visit.js';

  let { uuid, notes }: { uuid: string; notes: string } = $props();

  let text = $state('');
  let saved = $state<string>();
  let error = $state('');
  let draft: NotesDraft | undefined;
  // A new visit starts a new draft; a reload of the same visit keeps what is being typed.
  $effect.pre(() => {
    const visit = uuid;
    untrack(() => start(visit));
  });

  function start(visit: string) {
    text = notes;
    saved = error = '';
    draft = new NotesDraft(notes, async (value) => {
      try {
        const params = { path: { uuid: visit } };
        await unwrap(api.PATCH('/api/visits/{uuid}', { params, body: { notes: value } }));
        saved = house.clock.time(new Date());
        error = '';
      } catch (err) {
        error = (err as Error).message;
        throw err;
      }
    });
  }
</script>

<section class="surface p-4" aria-labelledby="notes">
  <label for="notes-text" id="notes" class="mb-2 block text-title font-semibold">Notes</label>
  <textarea
    id="notes-text"
    class="input min-h-24 resize-y"
    maxlength="2000"
    placeholder="Anything to remember, like 'took the spare key'"
    bind:value={text}
    oninput={() => draft?.change(text)}
    onblur={() => void draft?.flush().catch(() => {})}></textarea>
  <p class="mt-1 min-h-4 text-meta {error ? 'text-danger-text' : 'text-fg-3'}" aria-live="polite">
    {#if error}
      Not saved: {error}. Your text is still here.
    {:else if saved}
      Saved {saved}
    {/if}
  </p>
</section>
