<script lang="ts">
  import { api, media, unwrap, type Example, type Subject } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Modal from '#lib/components/Modal.svelte';
  import SubjectForm from '#lib/components/SubjectForm.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { money } from '#lib/format.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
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

<PageShell title="Known vehicles and people">
  <PageHeader
    title="Known vehicles and people"
    description="To add one, open a clip it is in, select its box and name it. One example is enough to start; correct mistakes the same way."
  >
    {#snippet actions()}
      <a class="btn btn-primary" href="/timeline?category=vehicle">
        <Icon name="plus" size={14} /> Choose from a clip
      </a>
    {/snippet}
  </PageHeader>

  {#if subjects.error}<ErrorState message={subjects.error} onretry={subjects.load} />{/if}
  {#if !subjects.data}
    {#if !subjects.error}<Skeleton count={3} height="h-40" />{/if}
  {:else if !subjects.data.length}
    <EmptyState
      icon="car"
      title="Nobody yet"
      description="Name the housekeeper's car once and you are told every time it arrives and leaves."
    />
  {:else}
    <div class="card-grid">
      {#each subjects.data as subject (subject.uuid)}
        <article class="surface flex flex-col gap-3 p-4">
          <div class="flex items-start gap-3">
            <span class="grid size-10 place-items-center rounded-control bg-surface-3 text-fg-2">
              <Icon name={subject.kind === 'vehicle' ? 'car' : 'user'} size={20} />
            </span>
            <div class="min-w-0 flex-1">
              <h2 class="text-title font-semibold break-words">{subject.name}</h2>
              <p class="text-meta text-fg-2">
                {subject.description || (subject.kind === 'vehicle' ? 'Vehicle' : 'Person')}
              </p>
            </div>
            {#if subject.here_since}<span class="chip chip-success">There now</span>{/if}
          </div>
          <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-meta">
            <dt class="text-fg-3">Last seen</dt>
            <dd>{subject.last_seen_at ? house.clock.when(subject.last_seen_at) : 'never'}</dd>
            <dt class="text-fg-3">Alerts</dt>
            <dd>
              {[subject.notify_arrival && 'arrival', subject.notify_departure && 'departure']
                .filter(Boolean)
                .join(' and ') || 'none'}
            </dd>
            {#if subject.pay_on_departure}
              <dt class="text-fg-3">Pay</dt>
              <dd>{money(subject.pay_amount) || 'yes'} after each visit</dd>
            {/if}
            {#if subject.plate}
              <dt class="text-fg-3">Plate</dt>
              <dd class="font-mono">{subject.plate}</dd>
            {/if}
          </dl>
          <div class="mt-auto flex flex-wrap gap-2">
            <button type="button" class="btn-sm" onclick={() => open(subject)}>
              <Icon name="images" size={14} />
              {subject.examples} example{subject.examples === 1 ? '' : 's'}
            </button>
            <button type="button" class="btn-sm" onclick={() => (editing = subject)}>
              <Icon name="pencil" size={14} /> Edit
            </button>
            <button
              type="button"
              class="btn-sm btn-ghost btn-icon ml-auto"
              aria-label="Delete {subject.name}"
              onclick={() => (removing = subject)}
            >
              <Icon name="trash-2" size={14} />
            </button>
          </div>
        </article>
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
        <ul class="grid grid-cols-3 gap-2">
          {#each group as example (example.uuid)}
            <li class="relative">
              {#if example.has_crop}
                <img
                  src={media.example(example.uuid)}
                  alt=""
                  class="aspect-4/3 w-full rounded-control object-cover"
                />
              {:else}
                <div class="aspect-4/3 rounded-control bg-surface-2"></div>
              {/if}
              {#if example.automatic}
                <span class="absolute bottom-1 left-1 rounded-chip bg-black/70 px-1 text-caption">
                  same picture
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
    <p class="mt-4 text-meta text-fg-2">
      Add an example at night as well: the camera has no colour then, so the car looks different.
    </p>
  </Modal>
{/if}
