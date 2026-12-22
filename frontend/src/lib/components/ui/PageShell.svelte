<script lang="ts">
  import type { Snippet } from 'svelte';

  let {
    title,
    wide = false,
    children,
  }: { title: string; wide?: boolean; children: Snippet } = $props();
</script>

<svelte:head>
  <title>{title} | OpenRingDetector</title>
</svelte:head>

<div class="mx-auto w-full px-4 py-6 md:px-6 {wide ? 'max-w-[110rem]' : 'max-w-7xl'}">
  {@render children()}
</div>
