/** The wildlife log and the morning snow pictures, as the API sends them. */
import { media } from './api/client';
import type { components } from './api/types';

export type Shot = components['schemas']['WildlifeShot'];
export type WildlifeMonth = components['schemas']['WildlifeMonth'];
export type SnowPicture = components['schemas']['SnowPictureOut'];
export type SnowReport = components['schemas']['SnowReport'];

/** One animal and several, as a heading and in a count. */
const NAMES: Record<string, [string, string]> = {
  bear: ['bear', 'Bears'],
  bobcat: ['bobcat', 'Bobcats'],
  coyote: ['coyote', 'Coyotes'],
  deer: ['deer', 'Deer'],
  fox: ['fox', 'Foxes'],
  raccoon: ['raccoon', 'Raccoons'],
  skunk: ['skunk', 'Skunks'],
  turkey: ['turkey', 'Turkeys'],
};

export function speciesName(label: string): string {
  return NAMES[label]?.[1] ?? label;
}

/** "1 bear clip, 12 deer clips" */
export function monthSummary(month: WildlifeMonth): string {
  return month.species
    .map((s) => `${s.clips} ${NAMES[s.label]?.[0] ?? s.label} ${s.clips === 1 ? 'clip' : 'clips'}`)
    .join(', ');
}

/** "2026-11" as "November 2026". */
export function monthTitle(month: string): string {
  return new Intl.DateTimeFormat('en-US', {
    timeZone: 'UTC',
    month: 'long',
    year: 'numeric',
  }).format(new Date(`${month}-15T12:00:00Z`));
}

/** The frame with the animal, else the clip's picture once that frame is gone. */
export function shotPicture(shot: Shot): string | undefined {
  if (shot.frame) return media.frame(shot.frame, 480);
  return shot.has_poster ? media.poster(shot.event, 480) : undefined;
}

export function snowPictureUrl(picture: SnowPicture): string {
  return `/api/snow/${picture.uuid}/picture`;
}
