<!-- A day told: the model's sentences, then the facts written by code. -->
<script lang="ts">
  import type { Summary } from '#lib/api/client.js';

  let { summary }: { summary: Summary } = $props();
</script>

{#if summary.text}<p class="text-body">{summary.text}</p>{/if}
{#if summary.facts}<p class="text-meta text-fg-2">{summary.facts}</p>{/if}
