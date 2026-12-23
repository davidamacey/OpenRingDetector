/**
 * The parts of the Overview the plan adds to `GET /api/overview` and `CameraOut`
 * (docs/design/ux_audit_plan.md, section 6.1): `known_lately`, `today`, `snapshot_requested_at`
 * and `last_motion_at`. Each is read from the answer when the server sends it, and otherwise
 * worked out from the routes there are, so the page shows the same thing either way.
 */
import { api, unwrap, type Visit } from './api/client';
import type { components } from './api/types';
import { bounds, shiftDay } from './activity';
import { loadDay, toSpan, type Mark, type VisitSpan } from './activityData';
import { ago } from './format';

export type Overview = components['schemas']['Overview'];
export type OverviewCamera = components['schemas']['OverviewCamera'];

export interface KnownLately {
  subject: string;
  subject_uuid: string;
  last_visit: VisitSpan | null;
  visits_this_week: number;
}

export interface Today {
  counts: Partial<Record<Mark['category'], number>>;
  marks: Mark[];
  starts_at: string;
  ends_at: string;
}

type Sent = Overview & { known_lately?: KnownLately[]; today?: Today };
type SentCamera = OverviewCamera & {
  snapshot_requested_at?: string | null;
  last_motion_at?: string | null;
};

type HouseClock = { endOfDay: (key: string) => string; dayKey: (at: string) => string };

/** When the server asked the camera for the picture on its way, if it says. */
export function requestedAt(camera: OverviewCamera): string | null {
  return (camera as SentCamera).snapshot_requested_at ?? null;
}

export function lastMotion(view: Overview, camera: OverviewCamera): string | null {
  return (camera as SentCamera).last_motion_at ?? view.last_event_at;
}

/** Under the camera picture: where it came from, when it was taken and how old that is. */
export function pictureLine(
  picture: { event: string | null; at: string },
  when: string,
  now = new Date()
): string {
  const from = picture.event ? 'Last clip,' : 'Live picture';
  return `${from} ${when} (${ago(picture.at, now)})`;
}

/** Each named subject's last visit and its visits in the last seven house days, newest first. */
export function lately(visits: Visit[], weekStart: string): KnownLately[] {
  const out = new Map<string, KnownLately>();
  for (const v of visits) {
    const k = out.get(v.subject_uuid) ?? {
      subject: v.subject,
      subject_uuid: v.subject_uuid,
      last_visit: toSpan(v),
      visits_this_week: 0,
    };
    if (v.arrived_at >= weekStart) k.visits_this_week += 1;
    out.set(v.subject_uuid, k);
  }
  return [...out.values()];
}

export async function loadKnownLately(view: Overview, clock: HouseClock): Promise<KnownLately[]> {
  const sent = (view as Sent).known_lately;
  if (sent) return sent;
  const page = await unwrap(api.GET('/api/visits', { params: { query: { limit: 50 } } }));
  const today = clock.dayKey(new Date().toISOString());
  return lately(page.items, bounds(shiftDay(today, -6), (k) => clock.endOfDay(k)).start);
}

export async function loadToday(view: Overview, clock: HouseClock): Promise<Today> {
  const sent = (view as Sent).today;
  if (sent) return sent;
  const day = await loadDay(clock.dayKey(new Date().toISOString()), clock);
  return { counts: day.counts, marks: day.marks, starts_at: day.starts_at, ends_at: day.ends_at };
}
