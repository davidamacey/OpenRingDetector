<!-- Names a new vehicle or person from a box and learns it. -->
<script lang="ts">
  import type { Detection, Subject } from '#lib/api/client.js';
  import { teach } from '#lib/teach.js';
  import Modal from './Modal.svelte';
  import SubjectForm from './SubjectForm.svelte';

  let {
    detection,
    onclose,
    onnamed,
  }: { detection: Detection; onclose: () => void; onnamed: () => void } = $props();
  const thing = $derived(detection.teachable === 'person' ? 'person' : 'vehicle');

  async function named(subject: Subject) {
    await teach(subject, detection.uuid, true);
    onnamed();
  }
</script>

<Modal title="Name this {thing}" {onclose}>
  <SubjectForm
    kind={detection.teachable ?? 'vehicle'}
    saveLabel="Save and learn"
    onsaved={named}
    oncancel={onclose}
  />
</Modal>
