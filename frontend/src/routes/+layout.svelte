<script lang="ts">
  import '../app.css';
  import { onMount, type Snippet } from 'svelte';
  import { page } from '$app/state';
  import Announcer from '#lib/components/Announcer.svelte';
  import AboutDialog from '#lib/components/shell/AboutDialog.svelte';
  import AppSidebar from '#lib/components/shell/AppSidebar.svelte';
  import SignIn from '#lib/components/shell/SignIn.svelte';
  import StatusChips from '#lib/components/shell/StatusChips.svelte';
  import Toasts from '#lib/components/Toasts.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import { item } from '#lib/navEntries.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { session } from '#lib/stores/session.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  let { children }: { children: Snippet } = $props();
  // Not among a phone's five tabs, so they are icons in its header.
  const HEADER = ['/alerts', '/system'].map(item);
  let about = $state(false);

  onMount(() => void session.check());
  $effect(() => {
    if (session.state === 'in') return system.poll(30);
  });
</script>

{#if session.state === 'out'}
  <SignIn />
{:else if session.state === 'unreachable'}
  <div class="mx-auto max-w-lg p-6">
    <ErrorState message="The server cannot be reached" onretry={() => session.check()} />
  </div>
{:else if session.state === 'in'}
  <a
    href="#main"
    class="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-control focus:bg-surface-3 focus:px-3 focus:py-2"
  >
    Skip to content
  </a>
  <div class="min-h-dvh md:flex">
    <AppSidebar onabout={() => (about = true)} />
    <div class="min-w-0 flex-1 pb-[calc(4.5rem+env(safe-area-inset-bottom))] md:pb-0">
      <header
        class="flex items-center justify-end gap-1 border-b border-line px-4 py-2 md:gap-2 md:px-6"
      >
        <button
          type="button"
          class="mr-auto flex min-h-11 min-w-11 items-center gap-2 rounded-control text-title font-semibold md:hidden"
          aria-label="About OpenRingDetector"
          aria-haspopup="dialog"
          onclick={() => (about = true)}
        >
          <img src="/favicon.svg" alt="" class="size-6 shrink-0 rounded-chip" />
          <span class="truncate max-[26rem]:sr-only">OpenRingDetector</span>
        </button>
        <StatusChips />
        {#if session.role === 'viewer'}
          <span class="chip shrink-0" title="{session.name}: you can look, but not change">
            View only
          </span>
        {/if}
        {#each HEADER as entry (entry.href)}
          <a
            href={entry.href}
            class="btn-sm btn-ghost btn-icon md:hidden {page.url.pathname.startsWith(entry.href)
              ? 'text-accent-text'
              : ''}"
            aria-label={entry.label}
            title={entry.label}
            aria-current={page.url.pathname.startsWith(entry.href) ? 'page' : undefined}
          >
            <Icon name={entry.icon} size={18} />
          </a>
        {/each}
        {#if session.required}
          <button
            type="button"
            class="btn-sm btn-ghost btn-icon"
            aria-label="Sign out"
            title="Sign out"
            onclick={async () => {
              const failed = await session.signOut();
              if (failed) toast.error(`Not signed out: ${failed}`);
            }}
          >
            <Icon name="log-out" size={14} />
          </button>
        {/if}
      </header>
      <main id="main" tabindex="-1" class="outline-none">
        {@render children()}
      </main>
    </div>
  </div>
{/if}

{#if about}
  <AboutDialog onclose={() => (about = false)} />
{/if}
<Toasts />
<Announcer />
