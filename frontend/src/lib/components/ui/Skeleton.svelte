<!-- Takes the room of what is loading, so that nothing jumps when it arrives. -->
<script lang="ts">
  let {
    shape,
    count = 3,
  }: { shape: 'cards' | 'rows' | 'split' | 'strip' | 'tile' | 'visit'; count?: number } = $props();
</script>

<div role="status" aria-label="Loading">
  {#if shape === 'cards'}
    <div class="card-grid">
      {#each { length: count } as _, i (i)}
        <div class="surface overflow-hidden">
          <div class="shimmer aspect-video bg-surface-2"></div>
          <div class="grid gap-2.5 p-3">
            <div class="shimmer h-5 w-20 rounded-chip bg-surface-2"></div>
            <div class="shimmer h-4 w-2/3 rounded-chip bg-surface-2"></div>
            <div class="shimmer h-3 w-1/2 rounded-chip bg-surface-2"></div>
          </div>
        </div>
      {/each}
    </div>
  {:else if shape === 'rows'}
    <div class="surface divide-y divide-line">
      {#each { length: count } as _, i (i)}
        <div class="flex h-16 items-center gap-3 p-3">
          <div class="shimmer size-8 rounded-control bg-surface-2"></div>
          <div class="grid flex-1 gap-2">
            <div class="shimmer h-4 w-1/3 rounded-chip bg-surface-2"></div>
            <div class="shimmer h-3 w-1/2 rounded-chip bg-surface-2"></div>
          </div>
        </div>
      {/each}
    </div>
  {:else if shape === 'strip'}
    <!-- Lanes of a day bar. -->
    <div class="grid gap-1.5">
      {#each { length: count } as _, i (i)}
        <div class="flex items-center gap-3">
          <div class="shimmer h-3 w-16 shrink-0 rounded-chip bg-surface-2"></div>
          <div class="shimmer h-6 flex-1 rounded-control bg-surface-2"></div>
        </div>
      {/each}
    </div>
  {:else if shape === 'tile'}
    <div class="surface w-full max-w-[30rem] overflow-hidden">
      <div class="shimmer aspect-video bg-surface-2"></div>
      <div class="grid gap-2 p-3">
        <div class="shimmer h-4 w-1/3 rounded-chip bg-surface-2"></div>
        <div class="shimmer h-3 w-2/3 rounded-chip bg-surface-2"></div>
      </div>
    </div>
  {:else if shape === 'visit'}
    <!-- The two pictures, the stay bar and a row of clips. -->
    <div class="split-grid">
      <div class="grid content-start gap-4">
        <div class="grid grid-cols-2 gap-3">
          <div class="shimmer aspect-video rounded-card bg-surface-2"></div>
          <div class="shimmer aspect-video rounded-card bg-surface-2"></div>
        </div>
        <div class="shimmer h-9 rounded-control bg-surface-2"></div>
        <div class="flex gap-2 overflow-hidden">
          {#each { length: 5 } as _, i (i)}
            <div class="shimmer aspect-video w-40 shrink-0 rounded-control bg-surface-2"></div>
          {/each}
        </div>
      </div>
      <div class="shimmer surface h-48"></div>
    </div>
  {:else}
    <div class="split-grid">
      <div class="shimmer surface aspect-video"></div>
      <div class="grid content-start gap-4">
        <div class="shimmer surface h-32"></div>
        <div class="shimmer surface h-40"></div>
      </div>
    </div>
  {/if}
</div>
