<!-- The stay that ended last, with the way to its report. Nothing before the first one. -->
<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { stayTitle } from '#lib/stayReport.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Icon from '../ui/Icon.svelte';

  const stays = new Resource(() =>
    unwrap(api.GET('/api/stays', { params: { query: { limit: 1 } } }))
  );
  $effect(() => {
    void stays.load();
  });
  const last = $derived(stays.data?.items[0]);
</script>

{#if last}
  <a
    href="/visits?show=stays"
    class="flex w-fit items-center gap-0.5 pt-2 text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
  >
    Last stay: {stayTitle(last, house.clock)}
    <Icon name="chevron-right" size={14} />
  </a>
{/if}
