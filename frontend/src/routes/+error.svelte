<script lang="ts">
  import { page } from '$app/state';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';

  const missing = $derived(page.status === 404);
</script>

<PageShell title={missing ? 'Page not found' : 'Something went wrong'}>
  <EmptyState
    icon={missing ? 'square-dashed' : 'triangle-alert'}
    title={missing ? 'There is no such page' : 'Something went wrong'}
    description={missing ? 'The link may be old.' : page.error?.message}
  >
    {#snippet action()}<a class="btn btn-primary" href="/">Go to the overview</a>{/snippet}
  </EmptyState>
</PageShell>
