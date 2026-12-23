<!-- The people of the house. Shown to owners only. -->
<script lang="ts">
  import { api, unwrap, type Person } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import CopyBlock from '#lib/components/CopyBlock.svelte';
  import Modal from '#lib/components/Modal.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { routeText } from '#lib/people.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { session } from '#lib/stores/session.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import PersonForm from './PersonForm.svelte';

  const people = new Resource(() => unwrap(api.GET('/api/users')));
  $effect(() => {
    void people.load();
  });

  let adding = $state(false);
  let editing = $state<Person>();
  let asking = $state<{ person: Person; remove: boolean }>();
  let token = $state('');

  function saved(made?: string) {
    adding = false;
    editing = undefined;
    token = made ?? '';
    void people.load();
  }

  async function confirmed({ person, remove }: { person: Person; remove: boolean }) {
    asking = undefined;
    const params = { path: { uuid: person.uuid } };
    try {
      if (remove) await unwrap(api.DELETE('/api/users/{uuid}', { params }));
      else token = (await unwrap(api.POST('/api/users/{uuid}/token', { params }))).token;
      await people.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

<section class="surface p-4" aria-labelledby="people">
  <div class="flex items-center justify-between gap-2">
    <h2 id="people" class="text-title font-semibold">People</h2>
    <button type="button" class="btn-sm" onclick={() => (adding = true)}>
      <Icon name="plus" size={14} /> Add a person
    </button>
  </div>
  <p class="mt-1 mb-3 text-body text-fg-2">
    Each one signs in with their own token and gets the alerts chosen for them.
    {#if !session.required}Set API_TOKEN in .env, or everyone can change everything.{/if}
  </p>
  {#if people.error}
    <ErrorState message={people.error} onretry={people.load} />
  {:else if !people.data}
    <Skeleton shape="rows" count={2} />
  {:else if !people.data.length}
    <p class="text-meta text-fg-3">Nobody added yet.</p>
  {:else}
    <ul class="grid gap-2">
      {#each people.data as person (person.uuid)}
        <li class="rounded-control border border-line bg-surface-0 p-3">
          <div class="flex flex-wrap items-center gap-2">
            <h3 class="text-body font-semibold">{person.name}</h3>
            <span class="chip">{person.role === 'owner' ? 'Owner' : 'Viewer'}</span>
            <span class="ml-auto flex gap-1">
              <button
                type="button"
                class="btn-sm btn-ghost btn-icon"
                aria-label="Edit {person.name}"
                title="Edit"
                onclick={() => (editing = person)}
              >
                <Icon name="pencil" size={14} />
              </button>
              <button
                type="button"
                class="btn-sm btn-ghost btn-icon"
                aria-label="New token for {person.name}"
                title="New token"
                onclick={() => (asking = { person, remove: false })}
              >
                <Icon name="refresh-cw" size={14} />
              </button>
              <button
                type="button"
                class="btn-sm btn-ghost btn-icon"
                aria-label="Remove {person.name}"
                title="Remove"
                onclick={() => (asking = { person, remove: true })}
              >
                <Icon name="trash-2" size={14} />
              </button>
            </span>
          </div>
          <p class="text-meta break-words text-fg-2">{routeText(person)}</p>
        </li>
      {/each}
    </ul>
  {/if}
</section>

{#if adding}
  <Modal title="Add a person" side onclose={() => (adding = false)}>
    <PersonForm onsaved={saved} oncancel={() => (adding = false)} />
  </Modal>
{/if}
{#if editing}
  <Modal title="Edit {editing.name}" side onclose={() => (editing = undefined)}>
    <PersonForm person={editing} onsaved={saved} oncancel={() => (editing = undefined)} />
  </Modal>
{/if}
{#if asking}
  {const ask = $derived(asking)}
  <ConfirmDialog
    title={ask.remove ? `Remove ${ask.person.name}?` : `A new token for ${ask.person.name}?`}
    message={ask.remove
      ? 'Their token stops working and they get no more alerts.'
      : 'The old token stops working and they have to sign in again.'}
    action={ask.remove ? 'Remove' : 'Make a new token'}
    onconfirm={() => confirmed(ask)}
    oncancel={() => (asking = undefined)}
  />
{/if}
{#if token}
  <Modal title="Their token" onclose={() => (token = '')}>
    <p class="mb-3 text-body text-fg-2">
      Give it to them now. It is not kept and cannot be shown again.
    </p>
    <CopyBlock label="Token" text={token} />
    <div class="mt-4 flex justify-end">
      <button type="button" class="btn btn-primary" onclick={() => (token = '')}>Done</button>
    </div>
  </Modal>
{/if}
