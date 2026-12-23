<script lang="ts">
  import { api, unwrap, type Subject } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Modal from '#lib/components/Modal.svelte';
  import ReviewQueue from '#lib/components/ReviewQueue.svelte';
  import SeenLately from '#lib/components/SeenLately.svelte';
  import SubjectCard from '#lib/components/SubjectCard.svelte';
  import SubjectForm from '#lib/components/SubjectForm.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { Resource } from '#lib/resource.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  $effect(() => {
    void subjects.load();
  });

  let editing = $state<Subject>();
  let removing = $state<Subject>();

  async function remove(subject: Subject) {
    removing = undefined;
    try {
      const params = { path: { uuid: subject.uuid } };
      await unwrap(api.DELETE('/api/subjects/{uuid}', { params }));
      toast.success(`${subject.name} deleted`);
      await subjects.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

{#snippet choose()}
  <a class="btn btn-primary" href="/timeline?category=vehicle">
    <Icon name="plus" size={14} /> Choose from a clip
  </a>
{/snippet}

<PageShell title="Known vehicles and people">
  <PageHeader
    title="Known vehicles and people"
    description="The vehicles and people you named. Open one to see its visits, clips and examples. To add one, open a clip it is in and select it."
  >
    {#snippet actions()}{#if subjects.data?.length}{@render choose()}{/if}{/snippet}
  </PageHeader>

  <ReviewQueue onanswered={subjects.load} />
  <SeenLately onnamed={subjects.load} />
  {#if subjects.error}
    <div class="mb-4"><ErrorState message={subjects.error} onretry={subjects.load} /></div>
  {/if}
  {#if !subjects.data}
    {#if !subjects.error}<Skeleton shape="cards" />{/if}
  {:else if !subjects.data.length}
    <EmptyState
      icon="car"
      title="Nobody named yet"
      description="Open a clip with the housekeeper's car, select the car and choose A new vehicle. From then on you are told each time it arrives and leaves."
      action={choose}
    />
  {:else}
    <div class="card-grid">
      {#each subjects.data as subject (subject.uuid)}
        <SubjectCard
          {subject}
          onedit={() => (editing = subject)}
          onremove={() => (removing = subject)}
        />
      {/each}
    </div>
  {/if}
</PageShell>

{#if editing}
  <Modal title="Edit {editing.name}" onclose={() => (editing = undefined)}>
    <SubjectForm
      subject={editing}
      onsaved={async () => {
        editing = undefined;
        await subjects.load();
      }}
      oncancel={() => (editing = undefined)}
    />
  </Modal>
{/if}
{#if removing}
  {const subject = $derived(removing)}
  <ConfirmDialog
    title="Delete {subject.name}?"
    message="Its examples and visits are deleted. The clips stay."
    onconfirm={() => remove(subject)}
    oncancel={() => (removing = undefined)}
  />
{/if}
