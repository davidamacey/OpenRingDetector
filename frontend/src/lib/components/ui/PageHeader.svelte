<script lang="ts">
  import type { Snippet } from 'svelte';

  let { title, description, actions }: { title: string; description?: string; actions?: Snippet } =
    $props();
</script>

<header class="mb-5 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
  <div class="min-w-0">
    <h1 class="text-h1 font-semibold">{title}</h1>
    {#if description}
      <p class="mt-0.5 max-w-prose text-body text-fg-2">{description}</p>
    {/if}
  </div>
  {#if actions}
    <div class="flex flex-wrap items-center gap-2">{@render actions()}</div>
  {/if}
</header>
