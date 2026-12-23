<script lang="ts">
  import { afterNavigate, goto } from '$app/navigation';
  import { page } from '$app/state';
  import { toneOf } from '#lib/activity.js';
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import DayStrip from '#lib/components/activity/DayStrip.svelte';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import VisitActions from '#lib/components/VisitActions.svelte';
  import VisitClips from '#lib/components/visit/VisitClips.svelte';
  import VisitNotes from '#lib/components/visit/VisitNotes.svelte';
  import VisitPay from '#lib/components/visit/VisitPay.svelte';
  import VisitPictures from '#lib/components/visit/VisitPictures.svelte';
  import { things } from '#lib/format.js';
  import { backTo } from '#lib/known.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import { stayWindow, timesLine, visitState } from '#lib/visit.js';
  import type { VisitDetail } from '#lib/visitData.js';

  const uuid = $derived(page.params.uuid ?? '');
  const one = $derived.by(() => {
    const id = uuid;
    const params = { path: { uuid: id } };
    return new Resource(() => unwrap(api.GET('/api/visits/{uuid}', { params })));
  });
  $effect(() => {
    void one.load();
  });
  const v = $derived(one.data);
  const status = $derived(v && visitState(v, house.clock));
  const bar = $derived(v && stayWindow(v.arrived_at, v.departed_at));
  const marks = $derived(
    (v?.clips ?? []).map((c) => ({
      uuid: c.uuid,
      at: c.occurred_at,
      lane: '',
      tone: toneOf(c.category),
      headline: c.subjects.join(' and ') || things(c.headline_labels) || 'Motion only',
      poster: c.has_poster,
      href: `/events/${c.uuid}`,
    }))
  );

  // A change to the visit keeps the clips already read.
  function changed(visit: Visit) {
    if (one.data) one.data = { ...one.data, ...visit } as VisitDetail;
  }

  let from = $state<string>();
  afterNavigate((nav) => {
    const path = nav.from?.url.pathname ?? '';
    // Stepping to the visit before or after keeps the way back to where the first one came from.
    if (nav.from && !path.startsWith('/visits/') && !path.startsWith('/events/'))
      from = path + nav.from.url.search;
  });
  const backLink = $derived(
    backTo(from, v ? { [v.subject_uuid]: v.subject } : {}, { href: '/visits', label: 'Visits' })
  );

  function onkeydown(e: KeyboardEvent) {
    const target = e.target as HTMLElement;
    if (!v || target.closest('input, textarea, select, dialog') || e.ctrlKey || e.metaKey) return;
    const to = e.key === 'ArrowLeft' ? v.previous : e.key === 'ArrowRight' ? v.next : null;
    if (to) void goto(`/visits/${to}`);
  }

  let removing = $state(false);
  async function remove() {
    removing = false;
    try {
      await unwrap(api.DELETE('/api/visits/{uuid}', { params: { path: { uuid } } }));
      toast.success('Visit deleted');
      await goto('/visits');
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

<svelte:window {onkeydown} />

<PageShell title={v ? `${v.subject}, ${house.clock.date(v.arrived_at)}` : 'Visit'}>
  <a
    href={backLink.href}
    class="mb-1 inline-flex min-h-8 items-center gap-1 text-body text-fg-2 hover:text-fg-1 max-md:min-h-11 pointer-coarse:min-h-11 md:mb-2"
  >
    <Icon name="arrow-left" size={14} />
    {backLink.label}
  </a>

  {#if one.missing}
    <EmptyState
      icon="wallet"
      title="This visit is not here"
      description="It may have been deleted."
    >
      {#snippet action()}<a class="btn btn-primary" href="/visits">Open visits</a>{/snippet}
    </EmptyState>
  {:else if one.error}
    <ErrorState message={one.error} onretry={one.load} />
  {:else if !v || !status || !bar}
    <Skeleton shape="visit" />
  {:else}
    <header class="mb-4 flex flex-wrap items-start gap-x-3 gap-y-2">
      <div class="min-w-0 flex-1 basis-72">
        <h1 class="flex flex-wrap items-center gap-x-3 gap-y-1 text-h1 font-semibold">
          <a href="/known/{v.subject_uuid}" class="hover:underline">{v.subject}</a>
          <span class="chip {status.chip}">
            {#if status.key === 'paid'}<Icon name="check" size={12} />{/if}
            {status.label}
          </span>
        </h1>
        <p class="mt-0.5 text-body text-fg-2 tabular-nums">{timesLine(v, house.clock)}</p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <VisitActions visit={v} onchange={changed} />
        <button
          type="button"
          class="btn-sm btn-ghost btn-icon"
          aria-label="Delete this visit"
          title="Delete this visit"
          onclick={() => (removing = true)}
        >
          <Icon name="trash-2" size={14} />
        </button>
      </div>
    </header>

    <div class="split-grid">
      <div class="grid min-w-0 content-start gap-5">
        <VisitPictures visit={v} />

        <section aria-labelledby="stay" class="surface p-3 sm:p-4">
          <h2 id="stay" class="mb-2 text-meta font-medium text-fg-2">The stay, with its clips</h2>
          <DayStrip
            start={bar.start}
            end={bar.end}
            lanes={[]}
            {marks}
            bands={[
              {
                uuid: v.uuid,
                from: v.arrived_at,
                to: v.departed_at,
                lane: '',
                label: v.subject,
                href: `/visits/${v.uuid}`,
              },
            ]}
            compact
            label="The stay of {v.subject} and the clips around it"
          />
        </section>

        <VisitClips clips={v.clips} more={v.clips_more} />

        <nav class="flex items-center justify-between gap-2" aria-label="Other visits">
          {#if v.previous}
            <a class="btn" href="/visits/{v.previous}" title="Previous visit (left key)">
              <Icon name="chevron-left" size={14} /> Previous visit
            </a>
          {:else}<span></span>{/if}
          {#if v.next}
            <a class="btn" href="/visits/{v.next}" title="Next visit (right key)">
              Next visit <Icon name="chevron-right" size={14} />
            </a>
          {/if}
        </nav>
      </div>

      <aside class="grid content-start gap-4">
        <VisitPay visit={v} onchange={changed} />
        <VisitNotes uuid={v.uuid} notes={v.notes} />
      </aside>
    </div>

    {#if status.key === 'to-pay'}
      <!-- On a phone the payment is in thumb reach, above the tab bar. -->
      <div
        class="fixed inset-x-0 bottom-[calc(3.5rem+env(safe-area-inset-bottom))] z-20 flex items-center justify-between gap-3 border-t border-line bg-surface-1 px-4 py-2 md:hidden"
      >
        <span class="text-body font-medium">{status.label}</span>
        <div class="flex gap-2"><VisitActions visit={v} onchange={changed} /></div>
      </div>
      <div class="h-16 md:hidden"></div>
    {/if}
  {/if}
</PageShell>

{#if removing && v}
  <ConfirmDialog
    title="Delete this visit?"
    message="{v.subject}, {house.clock.when(v.arrived_at)}. The clips stay."
    onconfirm={remove}
    oncancel={() => (removing = false)}
  />
{/if}
