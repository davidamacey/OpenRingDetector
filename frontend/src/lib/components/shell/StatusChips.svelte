<!--
  The state of the monitor at a glance. On a phone only the most pressing chip shows, so the
  header stays one row.
-->
<script lang="ts">
  import { system } from '#lib/stores/house.svelte.js';

  const checks = $derived(system.data?.checks ?? []);
  const failing = $derived(checks.filter((c) => c.state === 'error'));
  const todo = $derived(checks.filter((c) => c.state === 'todo'));
  const waiting = $derived(system.data?.waiting ?? 0);
  // Most pressing first; the first is the one a phone shows.
  const chips = $derived(
    [
      failing.length && { tone: 'chip-danger', text: failing[0].detail },
      waiting && {
        tone: 'chip-accent',
        text: `${waiting} clip${waiting === 1 ? '' : 's'} waiting`,
      },
      !failing.length && todo.length && { tone: 'chip-warn', text: `Setup: ${todo.length} to do` },
      !failing.length && !todo.length && { tone: 'chip-success', text: 'Watching' },
    ].filter((c): c is { tone: string; text: string } => Boolean(c))
  );
</script>

{#if system.error}
  <span class="chip chip-danger">Server unreachable</span>
{:else if system.data}
  {#each chips as c, i (c.text)}
    <!-- The queue and the checks are explained on Setup. -->
    <a
      href="/system"
      class="min-w-0 items-center max-md:min-h-11 pointer-coarse:min-h-11 {i
        ? 'hidden md:flex'
        : 'flex'}"
    >
      <span class="chip {c.tone} max-w-44 md:max-w-md"><span class="truncate">{c.text}</span></span>
    </a>
  {/each}
{/if}
