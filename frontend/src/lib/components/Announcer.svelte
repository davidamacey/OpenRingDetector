<!--
  A live region has to exist before its text changes. A modal dialog makes the rest of the page
  inert, so each dialog carries its own.
-->
<script lang="ts">
  import { announcer } from '#lib/announce.svelte.js';
</script>

<p class="sr-only" role="status">{announcer.text}</p>
