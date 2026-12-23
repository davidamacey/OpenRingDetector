<!-- The state of the monitor at a glance. -->
<script lang="ts">
  import { system } from '#lib/stores/house.svelte.js';

  const checks = $derived(system.data?.checks ?? []);
  const failing = $derived(checks.filter((c) => c.state === 'error'));
  const todo = $derived(checks.filter((c) => c.state === 'todo'));
</script>

{#snippet chip(href: string, tone: string, text: string)}
  <a {href} class="flex min-w-0 items-center max-md:min-h-11 pointer-coarse:min-h-11">
    <span class="chip {tone} max-w-52 md:max-w-md"><span class="truncate">{text}</span></span>
  </a>
{/snippet}

{#if system.error}
  <span class="chip chip-danger">Server unreachable</span>
{:else if system.data}
  {#if system.data.waiting}
    {@render chip(
      '/timeline',
      'chip-accent',
      `${system.data.waiting} clip${system.data.waiting === 1 ? '' : 's'} waiting`
    )}
  {/if}
  {#if failing.length}
    {@render chip('/system', 'chip-danger', failing[0].detail)}
  {:else if todo.length}
    {@render chip('/system', 'chip-warn', `Setup: ${todo.length} to do`)}
  {:else}
    {@render chip('/system', 'chip-success', 'Watching')}
  {/if}
{/if}
