<script lang="ts">
  import { afterNavigate } from '$app/navigation';
  import { page } from '$app/state';
  import { currentEntry, item, NAV, TABS, type NavItem } from '#lib/navEntries.js';
  import Icon from '../ui/Icon.svelte';
  import AboutDialog from './AboutDialog.svelte';

  // A clip stays under the entry it was opened from, through its neighbours too.
  let origin = $state('');
  afterNavigate((nav) => {
    const from = nav.from?.url.pathname;
    if (from && !from.startsWith('/events/')) origin = currentEntry(from);
    else if (!from) origin = '';
  });
  const current = $derived(currentEntry(page.url.pathname, origin));
  let about = $state(false);
  const tabs = TABS.map(item);
</script>

{#snippet link(entry: NavItem, phone: boolean)}
  <a
    href={entry.href}
    aria-current={current === entry.href ? 'page' : undefined}
    class={phone
      ? `flex min-h-14 flex-1 flex-col items-center justify-center gap-0.5 rounded-control px-1 text-caption ${current === entry.href ? 'text-accent-text' : 'text-fg-2 hover:text-fg-1'}`
      : `flex min-h-8 items-center gap-2.5 rounded-control px-2 py-1.5 text-body pointer-coarse:min-h-11 ${current === entry.href ? 'bg-accent-soft text-accent-text' : 'text-fg-2 hover:bg-surface-2 hover:text-fg-1'}`}
  >
    <Icon name={entry.icon} />
    {entry.label}
  </a>
{/snippet}

<!-- A sidebar from 768px. The column carries the background down the whole page; the
  navigation in it stays in view. -->
<div class="hidden w-52 shrink-0 border-r border-line bg-surface-1 md:block">
  <nav class="sticky top-0 flex h-dvh flex-col gap-4 overflow-y-auto p-3" aria-label="Main">
    <button
      type="button"
      class="flex min-h-8 items-center gap-2 rounded-control px-2 text-title font-semibold hover:bg-surface-2 pointer-coarse:min-h-11"
      aria-label="About OpenRingDetector"
      aria-haspopup="dialog"
      onclick={() => (about = true)}
    >
      <img src="/favicon.svg" alt="" class="size-6 rounded-chip" />
      OpenRingDetector
    </button>
    {#each NAV as group (group.label)}
      <div>
        <p class="mb-1 px-2 text-caption font-medium text-fg-3">{group.label}</p>
        {#each group.items as entry (entry.href)}
          {@render link(entry, false)}
        {/each}
      </div>
    {/each}
  </nav>
</div>

<!-- Five tabs on a phone; Alerts and Setup are in the header. -->
<nav
  class="fixed inset-x-0 bottom-0 z-30 flex justify-around border-t border-line bg-surface-1 pb-[env(safe-area-inset-bottom)] md:hidden"
  aria-label="Main"
>
  {#each tabs as entry (entry.href)}
    {@render link(entry, true)}
  {/each}
</nav>
{#if about}
  <AboutDialog onclose={() => (about = false)} />
{/if}
