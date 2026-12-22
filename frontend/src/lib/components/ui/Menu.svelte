<!--
  A button that opens a list of actions: the ARIA menu button pattern, trimmed from
  Cropwright's Menu and Popover. Arrows move, Home and End jump, Escape and a press outside close.
  https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/
-->
<script lang="ts">
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  export interface MenuItem {
    id: string;
    label: string;
    /** One line under the label saying what the item does. */
    hint?: string;
    icon?: IconName;
    disabled?: boolean;
    onselect: () => void;
  }

  let {
    label,
    items,
    icon,
    triggerClass = 'btn',
    disabled = false,
  }: {
    label: string;
    items: MenuItem[];
    icon?: IconName;
    triggerClass?: string;
    disabled?: boolean;
  } = $props();

  let open = $state(false);
  let root = $state<HTMLDivElement>();
  let trigger = $state<HTMLButtonElement>();

  function focusFirst(node: HTMLElement) {
    queueMicrotask(() =>
      node.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')?.focus()
    );
  }

  function onkeydown(e: KeyboardEvent) {
    if (!open) return;
    if (e.key === 'Escape') {
      e.stopPropagation();
      open = false;
      trigger?.focus();
      return;
    }
    const els = Array.from(
      root?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled])') ?? []
    );
    const at = els.indexOf(document.activeElement as HTMLElement);
    const next = {
      ArrowDown: (at + 1) % els.length,
      ArrowUp: (at - 1 + els.length) % els.length,
      Home: 0,
      End: els.length - 1,
    }[e.key];
    if (next === undefined || !els.length) return;
    e.preventDefault();
    els[next].focus();
  }

  function outside(e: Event) {
    if (open && root && !root.contains(e.target as Node)) open = false;
  }
</script>

<svelte:window onpointerdown={outside} onfocusin={outside} />

<div class="relative shrink-0" bind:this={root}>
  <button
    type="button"
    class={triggerClass}
    bind:this={trigger}
    aria-haspopup="menu"
    aria-expanded={open}
    {disabled}
    onclick={() => (open = !open)}
    {onkeydown}
  >
    {#if icon}<Icon name={icon} />{/if}
    {label}
    <Icon name="chevron-down" size={14} />
  </button>
  {#if open}
    <div
      role="menu"
      tabindex="-1"
      aria-label={label}
      class="absolute top-full right-0 z-40 mt-1 max-h-[70dvh] w-72 max-w-[calc(100vw-2rem)] overflow-y-auto rounded-card border border-line bg-surface-3 py-1 shadow-e3"
      {onkeydown}
      {@attach focusFirst}
    >
      {#each items as item (item.id)}
        <button
          type="button"
          role="menuitem"
          class="flex min-h-11 w-full items-start gap-2 px-3 py-1.5 text-left text-body hover:bg-surface-2 focus-visible:bg-surface-2 disabled:opacity-50"
          disabled={item.disabled}
          onclick={() => {
            open = false;
            trigger?.focus();
            item.onselect();
          }}
        >
          {#if item.icon}<Icon name={item.icon} size={14} class="mt-1" />{/if}
          <span class="flex flex-col">
            <span>{item.label}</span>
            {#if item.hint}<span class="text-meta text-fg-2">{item.hint}</span>{/if}
          </span>
        </button>
      {/each}
    </div>
  {/if}
</div>
