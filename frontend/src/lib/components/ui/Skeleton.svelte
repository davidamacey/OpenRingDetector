<!-- Takes the room of what is loading, so that nothing jumps when it arrives. -->
<script lang="ts">
  let { shape, count = 3 }: { shape: 'cards' | 'rows' | 'split'; count?: number } = $props();
</script>

<div role="status" aria-label="Loading" class="animate-pulse">
  {#if shape === 'cards'}
    <div class="card-grid">
      {#each { length: count } as _, i (i)}
        <div class="surface overflow-hidden">
          <div class="aspect-video bg-surface-2"></div>
          <div class="grid gap-2.5 p-3">
            <div class="h-5 w-20 rounded-chip bg-surface-2"></div>
            <div class="h-4 w-2/3 rounded-chip bg-surface-2"></div>
            <div class="h-3 w-1/2 rounded-chip bg-surface-2"></div>
          </div>
        </div>
      {/each}
    </div>
  {:else if shape === 'rows'}
    <div class="surface divide-y divide-line">
      {#each { length: count } as _, i (i)}
        <div class="flex h-16 items-center gap-3 p-3">
          <div class="size-8 rounded-control bg-surface-2"></div>
          <div class="grid flex-1 gap-2">
            <div class="h-4 w-1/3 rounded-chip bg-surface-2"></div>
            <div class="h-3 w-1/2 rounded-chip bg-surface-2"></div>
          </div>
        </div>
      {/each}
    </div>
  {:else}
    <div class="split-grid">
      <div class="surface aspect-video"></div>
      <div class="grid content-start gap-4">
        <div class="surface h-32"></div>
        <div class="surface h-40"></div>
      </div>
    </div>
  {/if}
</div>
