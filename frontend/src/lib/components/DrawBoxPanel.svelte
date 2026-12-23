<!--
  Names a vehicle on a clip by a box drawn around it, so also one that detection missed.
-->
<script lang="ts">
  import { api, media, unwrap, type Frame, type Subject } from '#lib/api/client.js';
  import DrawSurface from '#lib/components/DrawSurface.svelte';
  import { rectangle, toBox, type Point } from '#lib/drawing.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { teachBox } from '#lib/teach.js';
  import Modal from './Modal.svelte';
  import SubjectForm from './SubjectForm.svelte';
  import Icon from './ui/Icon.svelte';

  let { event, frame, onchange }: { event: string; frame: Frame; onchange: () => void } = $props();

  let open = $state(false);
  let naming = $state(false);
  let busy = $state(false);
  let drawn = $state.raw<Point[]>();
  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  const vehicles = $derived((subjects.data ?? []).filter((s) => s.kind === 'vehicle'));

  function start() {
    open = true;
    naming = false;
    drawn = undefined;
    void subjects.load();
  }

  async function learn(subject: Pick<Subject, 'uuid' | 'name'>) {
    if (!drawn) return;
    busy = true;
    if (await teachBox(subject, { event, t_s: frame.t_s, box: toBox(drawn) })) {
      open = false;
      onchange();
    } else if (naming) {
      // The new vehicle is saved by now: offer it in the list, not the form again.
      naming = false;
      await subjects.load();
    }
    busy = false;
  }
</script>

<section class="surface p-4" aria-labelledby="draw-box">
  <h2 id="draw-box" class="mb-1 text-title font-semibold">Missed a vehicle?</h2>
  <p class="mb-3 text-meta text-fg-2">
    Draw a box around a vehicle in this picture to say which one it is, also one with no box of its
    own.
  </p>
  <button type="button" class="btn" aria-haspopup="dialog" onclick={start}>
    <Icon name="square-dashed" size={14} /> Draw a box
  </button>
</section>

{#if open}
  <Modal title="Draw a box around the vehicle" wide onclose={() => (open = false)}>
    {#if naming}
      <SubjectForm
        kind="vehicle"
        saveLabel="Save and learn"
        onsaved={learn}
        oncancel={() => (naming = false)}
      />
    {:else}
      <DrawSurface
        mode="box"
        src={media.frame(frame.uuid, 1280)}
        alt="The clip, {Math.round(frame.t_s)} seconds in"
        label="Draw a box around the vehicle"
        shapes={drawn ? [{ points: rectangle(drawn[0], drawn[1]), tone: 'box', label: 'Box' }] : []}
        ondone={(points) => (drawn = points)}
      />
      {#if drawn}
        <p class="mt-3 mb-2 text-body">Which vehicle is it?</p>
        {#if subjects.error}
          <p class="mb-2 text-meta text-danger-text" role="alert">
            The known list cannot be read: {subjects.error}
          </p>
        {/if}
        <div class="flex flex-wrap gap-2">
          {#each vehicles as subject (subject.uuid)}
            <button type="button" class="btn-sm" disabled={busy} onclick={() => learn(subject)}>
              <Icon name="tag" size={14} /> This is {subject.name}
            </button>
          {/each}
          <button
            type="button"
            class="btn-sm btn-primary"
            disabled={busy}
            onclick={() => (naming = true)}
          >
            <Icon name="plus" size={14} /> A new vehicle
          </button>
        </div>
      {/if}
    {/if}
  </Modal>
{/if}
