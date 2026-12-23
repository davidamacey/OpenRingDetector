<script lang="ts">
  import { page } from '$app/state';
  import { currentEntry, NAV } from '#lib/navEntries.js';
  import Icon from '../ui/Icon.svelte';
  import AboutDialog from './AboutDialog.svelte';

  const current = $derived(currentEntry(page.url.pathname));
  let about = $state(false);
</script>

<!-- A bottom bar on a phone, a sidebar from 768px. -->
<nav
  class="fixed inset-x-0 bottom-0 z-30 flex justify-around border-t border-line bg-surface-1 pb-[env(safe-area-inset-bottom)] md:sticky md:inset-x-auto md:top-0 md:h-dvh md:w-52 md:shrink-0 md:flex-col md:justify-start md:gap-4 md:overflow-y-auto md:border-t-0 md:border-r md:p-3"
  aria-label="Main"
>
  <button
    type="button"
    class="hidden min-h-8 pointer-coarse:min-h-11 items-center gap-2 rounded-control px-2 text-title font-semibold hover:bg-surface-2 md:flex"
    aria-label="About OpenRingDetector"
    aria-haspopup="dialog"
    onclick={() => (about = true)}
  >
    <img src="/favicon.svg" alt="" class="size-6 rounded-chip" />
    OpenRingDetector
  </button>
  {#each NAV as group (group.label)}
    <div class="contents md:block">
      <p class="mb-1 hidden px-2 text-caption font-medium text-fg-3 md:block">{group.label}</p>
      {#each group.items as item (item.href)}
        <a
          href={item.href}
          aria-current={current === item.href ? 'page' : undefined}
          class="flex min-h-14 flex-1 flex-col items-center justify-center gap-0.5 rounded-control px-1 text-caption md:min-h-8 md:flex-row md:pointer-coarse:min-h-11 md:justify-start md:gap-2.5 md:px-2 md:py-1.5 md:text-body {current ===
          item.href
            ? 'text-accent-text md:bg-accent-soft'
            : 'text-fg-2 hover:text-fg-1 md:hover:bg-surface-2'}"
        >
          <Icon name={item.icon} />
          {item.label}
        </a>
      {/each}
    </div>
  {/each}
</nav>
{#if about}
  <AboutDialog onclose={() => (about = false)} />
{/if}
