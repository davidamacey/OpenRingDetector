<script lang="ts">
  import { api, media, unwrap, type Example, type Subject } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Modal from '#lib/components/Modal.svelte';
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
  let shown = $state<Subject>();
  let examples = $state.raw<Example[]>([]);

  async function open(subject: Subject) {
    try {
      const params = { path: { uuid: subject.uuid } };
      examples = await unwrap(api.GET('/api/subjects/{uuid}/examples', { params }));
      shown = subject;
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

  async function forget(example: Example) {
    try {
      const params = { path: { uuid: example.uuid } };
      await unwrap(api.DELETE('/api/examples/{uuid}', { params }));
      examples = examples.filter((e) => e.uuid !== example.uuid);
      await subjects.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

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
    description="The vehicles and people you named. When one arrives on a new clip a visit starts, and you are told as you chose here. To add one, open a clip it is in and select it."
  >
    {#snippet actions()}{#if subjects.data?.length}{@render choose()}{/if}{/snippet}
  </PageHeader>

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
          onexamples={() => open(subject)}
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
{#if shown}
  <Modal title="What {shown.name} looks like" side onclose={() => (shown = undefined)}>
    {#each [true, false] as positive (positive)}
      {const group = $derived(examples.filter((e) => e.positive === positive))}
      {#if group.length}
        <h3 class="mt-3 mb-2 text-body font-medium">
          {positive ? 'This is it' : 'This is not'}
        </h3>
        <ul class="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {#each group as example (example.uuid)}
            <li class="relative">
              {#if example.has_crop}
                <img
                  src={media.example(example.uuid)}
                  alt=""
                  loading="lazy"
                  class="aspect-4/3 w-full rounded-control object-cover"
                />
              {:else}
                <div class="aspect-4/3 rounded-control bg-surface-2"></div>
              {/if}
              {#if example.automatic}
                <span class="absolute bottom-1 left-1 rounded-chip bg-black/70 px-1 text-caption">
                  Added for you
                </span>
              {/if}
              <button
                type="button"
                class="btn-sm btn-icon absolute top-1 right-1"
                aria-label="Remove this example"
                onclick={() => forget(example)}
              >
                <Icon name="x" size={12} />
              </button>
            </li>
          {/each}
        </ul>
      {/if}
    {/each}
    {#if examples.some((e) => e.automatic)}
      <p class="mt-4 text-meta text-fg-2">
        Added for you: the other vehicles or people in a picture you taught from.
      </p>
    {/if}
    <p class="mt-4 text-meta text-fg-2">
      Add an example at night as well: the camera has no colour then, so the car looks different.
    </p>
  </Modal>
{/if}
