/** Text for screen readers. `Announcer` renders it; a repeated message still counts as new. */
import { untrack } from 'svelte';

export const announcer = $state({ text: '' });

export function announce(text: string): void {
  untrack(() => (announcer.text = announcer.text === text ? `${text}\u00a0` : text));
}

/** For when the control that had focus is removed from the page. */
export function focusMain(): void {
  document.getElementById('main')?.focus();
}
