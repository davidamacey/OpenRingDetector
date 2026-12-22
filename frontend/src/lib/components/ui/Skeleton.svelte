<script lang="ts">
  let { count = 3, height = 'h-28' }: { count?: number; height?: string } = $props();
</script>

<div role="status" aria-label="Loading" class="card-grid animate-pulse">
  {#each { length: count } as _, i (i)}
    <div class="surface {height}" aria-hidden="true"></div>
  {/each}
</div>
