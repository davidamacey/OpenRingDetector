/** How the state of the house is told and chosen. */
import type { components } from './api/types';
import type { Clock } from './format';

export type House = components['schemas']['HouseOut'];
export type HouseChoice = components['schemas']['HouseEdit']['state'];

const NAMES: Record<House['state'], string> = { empty: 'Empty', guests: 'Guests', owner: 'Owner' };

export const HOUSE_OPTIONS: { value: HouseChoice; label: string }[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'empty', label: NAMES.empty },
  { value: 'guests', label: NAMES.guests },
  { value: 'owner', label: NAMES.owner },
];

export const houseName = (house: House) => NAMES[house.state];

/** A state set by hand is chosen; anything the server worked out is Auto. */
export const houseChoice = (house: House): HouseChoice =>
  house.source === 'manual' ? house.state : 'auto';

const SOURCES: Record<House['source'], string> = {
  manual: 'Set by hand',
  car: 'A car you have not named is parked',
  ical: 'From the booking calendar',
  none: 'Nothing says anyone is staying',
};

export function houseWhy(house: House, clock: Clock, now = new Date()): string {
  const when = house.until
    ? `, until ${clock.when(house.until, now)}`
    : house.since && house.source !== 'none'
      ? `, since ${clock.when(house.since, now)}`
      : '';
  return `${SOURCES[house.source]}${when}.`;
}
