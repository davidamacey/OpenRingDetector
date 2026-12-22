<script lang="ts">
  import { api, unwrap, type Subject, type SubjectEdit } from '#lib/api/client.js';

  let {
    subject,
    kind = 'vehicle',
    saveLabel = 'Save',
    onsaved,
    oncancel,
  }: {
    subject?: Subject;
    kind?: 'vehicle' | 'person';
    saveLabel?: string;
    onsaved: (subject: Subject) => void | Promise<void>;
    oncancel: () => void;
  } = $props();

  const id = $props.id();
  // The form starts from the subject it was opened with and keeps its own copy.
  // svelte-ignore state_referenced_locally
  let form = $state({
    name: subject?.name ?? '',
    kind: subject?.kind ?? kind,
    description: subject?.description ?? '',
    plate: subject?.plate ?? '',
    notify_arrival: subject?.notify_arrival ?? true,
    notify_departure: subject?.notify_departure ?? true,
    pay_on_departure: subject?.pay_on_departure ?? false,
    pay_amount: subject?.pay_amount ?? '',
    pay_url: subject?.pay_url ?? '',
  });
  let error = $state('');
  let busy = $state(false);

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    error = '';
    const body: SubjectEdit = { ...form, pay_amount: String(form.pay_amount) || null };
    try {
      const saved = subject
        ? await unwrap(
            api.PUT('/api/subjects/{uuid}', { params: { path: { uuid: subject.uuid } }, body })
          )
        : await unwrap(api.POST('/api/subjects', { body }));
      await onsaved(saved);
    } catch (err) {
      error = (err as Error).message;
    }
    busy = false;
  }
</script>

<form class="grid gap-3" onsubmit={submit}>
  <div>
    <label class="label" for="{id}-name">Name, as alerts will say it</label>
    <input
      id="{id}-name"
      class="input"
      required
      maxlength="80"
      placeholder={form.kind === 'vehicle' ? 'Housekeeper' : 'First name'}
      bind:value={form.name}
    />
  </div>
  <div class="grid gap-3 sm:grid-cols-2">
    <div>
      <label class="label" for="{id}-description">Note (optional)</label>
      <input id="{id}-description" class="input" maxlength="200" bind:value={form.description} />
    </div>
    {#if form.kind === 'vehicle'}
      <div>
        <label class="label" for="{id}-plate">Licence plate (optional)</label>
        <input id="{id}-plate" class="input" maxlength="12" bind:value={form.plate} />
      </div>
    {/if}
  </div>
  <fieldset class="grid gap-2">
    <legend class="label">Tell me when they</legend>
    <label class="flex items-center gap-2 text-body">
      <input type="checkbox" bind:checked={form.notify_arrival} /> arrive
    </label>
    <label class="flex items-center gap-2 text-body">
      <input type="checkbox" bind:checked={form.notify_departure} /> leave
    </label>
    <label class="flex items-center gap-2 text-body">
      <input type="checkbox" bind:checked={form.pay_on_departure} /> leave and have to be paid
    </label>
  </fieldset>
  {#if form.pay_on_departure}
    <div class="grid gap-3 sm:grid-cols-[8rem_1fr]">
      <div>
        <label class="label" for="{id}-amount">Amount ($)</label>
        <input
          id="{id}-amount"
          class="input"
          type="number"
          min="0"
          step="0.01"
          bind:value={form.pay_amount}
        />
      </div>
      <div>
        <label class="label" for="{id}-url">Payment link (optional)</label>
        <input
          id="{id}-url"
          class="input"
          type="url"
          placeholder="https://venmo.com/u/name"
          bind:value={form.pay_url}
        />
      </div>
    </div>
    <p class="text-meta text-fg-2">
      You get a reminder every day until you mark the visit as paid. The link becomes a button in
      the alert.
    </p>
  {/if}
  {#if error}<p class="text-meta text-danger-text" role="alert">{error}</p>{/if}
  <div class="flex justify-end gap-2">
    <button type="button" class="btn" onclick={oncancel}>Cancel</button>
    <button type="submit" class="btn btn-primary" disabled={busy}>{saveLabel}</button>
  </div>
</form>
