<!-- Clips of the last two weeks that have no description: ask for them. -->
<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import Icon from '#lib/components/ui/Icon.svelte';
  import { Resource } from '#lib/resource.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import { cloudSenders, olderLabel } from '#lib/summaries.js';

  let { clips }: { clips: number } = $props();
  let asking = $state(false);

  const models = new Resource(() => unwrap(api.GET('/api/llm-providers')));
  $effect(() => {
    void models.load();
  });
  const senders = $derived(cloudSenders(models.data?.providers ?? []));

  async function ask() {
    asking = true;
    try {
      const { queued } = await unwrap(api.POST('/api/events/describe', { body: { days: 14 } }));
      toast.success(`${queued} ${queued === 1 ? 'clip waits' : 'clips wait'} for a description`);
      await system.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
    asking = false;
  }
</script>

{#if senders.length}
  <p class="mt-2 text-meta text-warn-text">
    Their pictures may be sent to {senders.join(' or ')}.
  </p>
{/if}
<!-- Not before it is known where the pictures may go. -->
<button type="button" class="btn-sm mt-2" disabled={asking || !models.data} onclick={ask}>
  <Icon name="sparkles" size={14} />
  {olderLabel(clips)}
</button>
