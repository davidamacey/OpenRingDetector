import { Clock } from '#lib/format.js';
import { system } from './house.svelte.js';

const browserZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
const clock = $derived(new Clock(system.data?.timezone ?? browserZone));

/** The house's clock; reads as reactive state. */
export const house = {
  get clock() {
    return clock;
  },
};
