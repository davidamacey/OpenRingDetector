import { Clock } from '#lib/format.js';
import { system } from './house.svelte.js';

const browserZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
// The zone is a string, so a poll that brings the same zone keeps the same clock and does not
// re-run everything that reads it.
const zone = $derived(system.data?.timezone ?? browserZone);
const clock = $derived(new Clock(zone));

/** The house's clock; reads as reactive state. */
export const house = {
  get clock() {
    return clock;
  },
};
