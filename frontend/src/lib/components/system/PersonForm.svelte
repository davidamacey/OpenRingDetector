<!-- One person: name, what they may do, which alerts they get and where. -->
<script lang="ts">
  import { untrack } from 'svelte';
  import { api, unwrap, type Person, type PersonEdit } from '#lib/api/client.js';
  import { blank, KINDS, randomTopic, toEdit, toggled } from '#lib/people.js';

  let {
    person,
    onsaved,
    oncancel,
  }: {
    person?: Person;
    /** The token of a new person, which is shown this once. */
    onsaved: (token?: string) => void;
    oncancel: () => void;
  } = $props();
  const id = $props.id();

  // The form starts from the person it was opened with and keeps its own copy.
  let form = $state<Required<PersonEdit>>(untrack(() => (person ? toEdit(person) : blank())));
  let error = $state('');
  let busy = $state(false);

  async function save(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    error = '';
    try {
      if (person) {
        const params = { path: { uuid: person.uuid } };
        await unwrap(api.PUT('/api/users/{uuid}', { params, body: form }));
        onsaved();
      } else {
        onsaved((await unwrap(api.POST('/api/users', { body: form }))).token);
      }
    } catch (err) {
      error = (err as Error).message;
    }
    busy = false;
  }
</script>

<form class="grid gap-3" onsubmit={save}>
  <div>
    <label class="label" for="{id}-name">Name</label>
    <input id="{id}-name" class="input" required maxlength="80" bind:value={form.name} />
  </div>
  <div>
    <label class="label" for="{id}-role">May</label>
    <select id="{id}-role" class="input" bind:value={form.role}>
      <option value="viewer">Only look</option>
      <option value="owner">Change everything</option>
    </select>
  </div>
  <fieldset>
    <legend class="label">Gets these alerts</legend>
    <div class="grid sm:grid-cols-2">
      {#each KINDS as k (k.kind)}
        <label class="check">
          <input
            type="checkbox"
            checked={form.kinds.includes(k.kind)}
            onchange={(e) => (form.kinds = toggled(form.kinds, k.kind, e.currentTarget.checked))}
          />
          {k.label}
        </label>
      {/each}
    </div>
  </fieldset>
  <div>
    <label class="label" for="{id}-topic">Their ntfy topic</label>
    <div class="flex gap-2">
      <input
        id="{id}-topic"
        class="input min-w-0 flex-1"
        maxlength="64"
        pattern="[\-_A-Za-z0-9]*"
        autocomplete="off"
        aria-describedby="{id}-topic-help"
        bind:value={form.ntfy_topic}
      />
      <button type="button" class="btn" onclick={() => (form.ntfy_topic = randomTopic())}>
        Random
      </button>
    </div>
    <p id="{id}-topic-help" class="mt-1 text-meta text-fg-3">
      They subscribe to it in the ntfy app. Anyone who knows it can read it.
    </p>
  </div>
  <div>
    <label class="label" for="{id}-email">Email (optional)</label>
    <input id="{id}-email" class="input" type="email" maxlength="254" bind:value={form.email} />
  </div>
  {#if error}<p class="text-meta text-danger-text" role="alert">{error}</p>{/if}
  <div class="flex justify-end gap-2">
    <button type="button" class="btn" onclick={oncancel}>Cancel</button>
    <button type="submit" class="btn btn-primary" disabled={busy}>Save</button>
  </div>
</form>
