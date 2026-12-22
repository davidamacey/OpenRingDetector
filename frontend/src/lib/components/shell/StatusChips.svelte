<!-- The state of the monitor at a glance. -->
<script lang="ts">
  import { system } from '#lib/stores/house.svelte.js';

  const checks = $derived(system.data?.checks ?? []);
  const failing = $derived(checks.filter((c) => c.state === 'error'));
  const todo = $derived(checks.filter((c) => c.state === 'todo'));
</script>

{#if system.error}
  <span class="chip chip-danger">Server unreachable</span>
{:else if system.data}
  {#if system.data.waiting}
    <a href="/timeline" class="chip chip-accent">
      {system.data.waiting} clip{system.data.waiting === 1 ? '' : 's'} waiting
    </a>
  {/if}
  {#if failing.length}
    <a href="/system" class="chip chip-danger">{failing[0].detail}</a>
  {:else if todo.length}
    <a href="/system" class="chip chip-warn">Setup: {todo.length} to do</a>
  {:else}
    <a href="/system" class="chip chip-success">Watching</a>
  {/if}
{/if}
