<script lang="ts">
  import { goto } from '$app/navigation';
  import { page } from '$app/state';
  import { api, unwrap } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Modal from '#lib/components/Modal.svelte';
  import SubjectClips from '#lib/components/subject/SubjectClips.svelte';
  import SubjectExamples from '#lib/components/subject/SubjectExamples.svelte';
  import SubjectFacts from '#lib/components/subject/SubjectFacts.svelte';
  import SubjectHeader from '#lib/components/subject/SubjectHeader.svelte';
  import SubjectHistory from '#lib/components/subject/SubjectHistory.svelte';
  import SubjectPatterns from '#lib/components/subject/SubjectPatterns.svelte';
  import PayLog from '#lib/components/subject/PayLog.svelte';
  import SubjectForm from '#lib/components/SubjectForm.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import { historyFrom, loadStats, loadSubjectVisits, visitsThisWeek } from '#lib/visitData.js';

  const uuid = $derived(page.params.uuid ?? '');
  const one = $derived.by(() => {
    const params = { path: { uuid } };
    return {
      subject: new Resource(() => unwrap(api.GET('/api/subjects/{uuid}', { params }))),
      examples: new Resource(() => unwrap(api.GET('/api/subjects/{uuid}/examples', { params }))),
      // Six months of visits draw the history strip; with them come its habits.
      history: new Resource(async () => {
        const visits = await loadSubjectVisits(uuid, historyFrom(house.clock));
        return { visits, stats: await loadStats(uuid, visits, house.clock) };
      }),
    };
  });
  const s = $derived(one.subject.data);
  $effect(() => {
    void one.subject.load();
    void one.examples.load();
    void one.history.load();
  });
  const history = $derived(one.history.data);
  const picture = $derived(one.examples.data?.find((e) => e.positive && e.has_crop));

  let editing = $state(false);
  let removing = $state(false);

  async function remove() {
    removing = false;
    try {
      await unwrap(api.DELETE('/api/subjects/{uuid}', { params: { path: { uuid } } }));
      toast.success(`${s?.name} deleted`);
      await goto('/known');
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

<PageShell title={s?.name ?? 'Known'}>
  <a
    href="/known"
    class="mb-1 inline-flex min-h-8 items-center gap-1 text-body text-fg-2 hover:text-fg-1 max-md:min-h-11 pointer-coarse:min-h-11 md:mb-2"
  >
    <Icon name="arrow-left" size={14} /> Known
  </a>
  {#if one.subject.missing}
    <EmptyState
      icon="car"
      title="Not known any more"
      description="It may have been deleted, or the link may be wrong."
    />
  {:else if one.subject.error}
    <ErrorState message={one.subject.error} onretry={one.subject.load} />
  {:else if !s}
    <Skeleton shape="split" />
  {:else}
    <div class="grid gap-6">
      <SubjectHeader
        subject={s}
        {picture}
        onedit={() => (editing = true)}
        onremove={() => (removing = true)}
      />
      <SubjectFacts subject={s} week={visitsThisWeek(s, history?.visits ?? [], house.clock)} />
      <SubjectHistory
        name={s.name}
        last={s.last_seen_at}
        visits={history?.visits}
        error={one.history.error}
        onretry={one.history.load}
      />
      <SubjectPatterns
        stats={history?.stats}
        error={one.history.error}
        onretry={one.history.load}
      />
      <PayLog subject={s.uuid} name={s.name} totals={history?.stats.per_month ?? []} />
      <SubjectClips subject={s.uuid} />
      {#if one.examples.data}
        <SubjectExamples
          name={s.name}
          examples={one.examples.data}
          onchange={() => {
            void one.examples.load();
            void one.subject.load();
          }}
        />
      {/if}
    </div>
  {/if}
</PageShell>

{#if editing && s}
  <Modal title="Edit {s.name}" onclose={() => (editing = false)}>
    <SubjectForm
      subject={s}
      onsaved={async () => {
        editing = false;
        await one.subject.load();
      }}
      oncancel={() => (editing = false)}
    />
  </Modal>
{/if}
{#if removing && s}
  <ConfirmDialog
    title="Delete {s.name}?"
    message="Its examples and visits are deleted. The clips stay."
    onconfirm={remove}
    oncancel={() => (removing = false)}
  />
{/if}
