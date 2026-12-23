/** Text for screen readers. `Announcer` renders it; a repeated message still counts as new. */
import { untrack } from 'svelte';

export const announcer = $state({ text: '' });

export function announce(text: string): void {
  untrack(() => (announcer.text = announcer.text === text ? `${text}\u00a0` : text));
}
