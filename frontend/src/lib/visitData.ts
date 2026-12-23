/**
 * The data of the Visit page, the subject page and a clip's visit, in the shapes of the plan's
 * API (docs/design/ux_audit_plan.md, section 6.1): `GET /api/visits/{uuid}`, `PATCH notes`,
 * `GET /api/subjects/{uuid}/stats`, `SubjectDetail.visits_this_week` and `EventDetail.visits`,
 * `previous` and `next`. Each is read from the server when it has it, and otherwise put together
 * from the routes there are; the pages only see these shapes, so the switch is in this file.
 */
import {
  api,
  ApiError,
  unwrap,
  type CabinEvent,
  type Category,
  type Detection,
  type SubjectDetail,
  type Visit,
} from './api/client';
import type { components } from './api/types';
import { shiftDay } from './activity';
import { toSpan, type VisitSpan } from './activityData';
import type { Clock } from './format';
import type { Page } from './pager.svelte';
import { mondayOf, statsFrom, type SubjectStats } from './patterns';
import { closestClips, neighbours } from './visit';

type EventDetail = components['schemas']['EventDetail'];

export interface VisitClip {
  uuid: string;
  occurred_at: string;
  category: Category;
  headline_labels: Record<string, number>;
  subjects: string[];
  has_poster: boolean;
  duration_s: number | null;
  /** The visit's vehicle or person is in it. */
  shows_subject: boolean;
}

export interface VisitDetail extends Visit {
  /** Null when the server cannot keep notes yet. */
  notes: string | null;
  arrival_frame: string | null;
  departure_frame: string | null;
  /** The camera's clips from five minutes before to five minutes after, oldest first. */
  clips: VisitClip[];
  clips_more: boolean;
  previous: string | null;
  next: string | null;
}

const PAGE = 100;
/** As the plan's API: at most this many clips of a visit. */
const VISIT_CLIPS = 200;
const AROUND = 5 * 60_000;

type Answer<T> = Promise<{ data?: T; error?: unknown; response: Response }>;
type LooseGet = <T>(path: string, init: { params: object }) => Answer<T>;

/** A route the server may not have yet: its answer, or undefined when it does not know it. */
async function newer<T>(path: string, params: object): Promise<T | undefined> {
  try {
    return await unwrap((api.GET as unknown as LooseGet)<T>(path, { params }));
  } catch (err) {
    const unknown =
      err instanceof ApiError &&
      (err.status === 405 || (err.status === 404 && err.message === 'Not Found'));
    if (unknown) return undefined;
    throw err;
  }
}

/** Pages of a list, newest first, until `done` says so or `pages` were read. */
async function pages<T>(
  read: (cursor: string | undefined) => Promise<Page<T>>,
  done: (items: T[]) => boolean,
  max: number
): Promise<{ items: T[]; more: boolean }> {
  const items: T[] = [];
  let cursor: string | undefined;
  for (let n = 0; n < max; n++) {
    const page = await read(cursor);
    items.push(...page.items);
    cursor = page.next ?? undefined;
    if (!cursor || done(items)) break;
  }
  return { items, more: Boolean(cursor) };
}

const visitPage = (query: { subject?: string; from?: string; cursor?: string }) =>
  unwrap(api.GET('/api/visits', { params: { query: { ...query, limit: PAGE } } }));

async function clipsOf(v: Visit): Promise<{ clips: VisitClip[]; more: boolean }> {
  const ends = v.arrival_event ?? v.departure_event;
  const camera = ends
    ? (await unwrap(api.GET('/api/events/{uuid}', { params: { path: { uuid: ends } } })))
        .camera_uuid
    : undefined;
  const from = new Date(Date.parse(v.arrived_at) - AROUND).toISOString();
  const to = new Date(
    (v.departed_at ? Date.parse(v.departed_at) : Date.now()) + AROUND
  ).toISOString();
  const read = (cursor: string | undefined) =>
    unwrap(
      api.GET('/api/events', { params: { query: { from, to, camera, cursor, limit: PAGE } } })
    );
  const { items, more } = await pages(read, (all) => all.length >= VISIT_CLIPS, 3);
  const clips = items
    .filter((e) => e.camera === v.camera)
    .slice(0, VISIT_CLIPS)
    .reverse()
    .map((e: CabinEvent) => ({
      uuid: e.uuid,
      occurred_at: e.occurred_at,
      category: e.category,
      headline_labels: e.labels,
      subjects: e.subjects,
      has_poster: e.has_poster,
      duration_s: e.duration_s,
      shows_subject: e.subjects.includes(v.subject),
    }));
  return { clips, more: more || items.length > VISIT_CLIPS };
}

/** One visit with its clips, pictures, notes and the subject's visits either side. */
export async function loadVisit(uuid: string): Promise<VisitDetail> {
  const sent = await newer<VisitDetail>('/api/visits/{uuid}', { path: { uuid } });
  if (sent) return sent;
  const all = await pages(
    (cursor) => visitPage({ cursor }),
    (items) => items.some((v) => v.uuid === uuid),
    20
  );
  const v = all.items.find((i) => i.uuid === uuid);
  if (!v) throw new ApiError('This visit is not here', 404);
  const [own, clips] = await Promise.all([
    pages(
      (cursor) => visitPage({ subject: v.subject_uuid, cursor }),
      (items) => items.at(-1)?.uuid !== uuid && items.some((i) => i.uuid === uuid),
      20
    ),
    clipsOf(v),
  ]);
  return {
    ...v,
    notes: null,
    arrival_frame: null,
    departure_frame: null,
    clips: clips.clips,
    clips_more: clips.more,
    ...neighbours(own.items, uuid),
  };
}

/** Saves a visit's notes; the server strips them. */
export async function saveNotes(uuid: string, notes: string): Promise<Visit> {
  const body = { notes } as components['schemas']['VisitEdit'];
  return unwrap(api.PATCH('/api/visits/{uuid}', { params: { path: { uuid } }, body }));
}

/** A subject's visits since `from`, newest first. */
export async function loadSubjectVisits(subject: string, from: string): Promise<Visit[]> {
  const read = (cursor: string | undefined) => visitPage({ subject, from, cursor });
  return (await pages(read, () => false, 5)).items;
}

/** Its habits over the last twelve weeks. */
export async function loadStats(
  subject: string,
  visits: Visit[],
  clock: Clock
): Promise<SubjectStats> {
  const params = { path: { uuid: subject }, query: { weeks: 12 } };
  const sent = await newer<SubjectStats>('/api/subjects/{uuid}/stats', params);
  return sent ?? statsFrom(visits, clock, 12, clock.dayKey(new Date()));
}

/** Its visits since Monday at the house. */
export function visitsThisWeek(subject: SubjectDetail, visits: Visit[], clock: Clock): number {
  const sent = (subject as SubjectDetail & { visits_this_week?: number }).visits_this_week;
  if (sent !== undefined) return sent;
  const monday = mondayOf(clock.dayKey(new Date()));
  return visits.filter((v) => clock.dayKey(v.arrived_at) >= monday).length;
}

export interface ClipContext {
  /** The visits of those seen in the clip that were going on at its time. */
  visits: VisitSpan[];
  /** The clips before and after it on the same day. */
  previous: string | null;
  next: string | null;
}

type SentDetail = EventDetail & Partial<ClipContext>;

/** The visits a clip is part of and its neighbours on the day. */
export async function loadClipContext(
  e: EventDetail,
  known: Detection[],
  clock: Clock
): Promise<ClipContext> {
  const sent = e as SentDetail;
  if (sent.visits && sent.previous !== undefined && sent.next !== undefined)
    return { visits: sent.visits, previous: sent.previous, next: sent.next };
  const at = e.occurred_at;
  const end = clock.endOfDay(clock.dayKey(at));
  const [visits, older, newer] = await Promise.all([
    Promise.all(
      known.map((d) =>
        unwrap(
          api.GET('/api/subjects/{uuid}/visit', {
            params: { path: { uuid: d.subject_uuid! }, query: { at } },
          })
        )
      )
    ),
    unwrap(api.GET('/api/events', { params: { query: { to: at, limit: 2 } } })),
    pages(
      (cursor) =>
        unwrap(
          api.GET('/api/events', { params: { query: { from: at, to: end, cursor, limit: PAGE } } })
        ),
      () => false,
      5
    ),
  ]);
  return {
    visits: visits.filter((v): v is Visit => Boolean(v)).map(toSpan),
    ...closestClips(e.uuid, at, older.items, newer.items, clock),
  };
}

/** When the 26 weeks the subject page can show begin: the start of a Monday at the house. */
export const historyFrom = (clock: Clock) =>
  clock.endOfDay(shiftDay(mondayOf(clock.dayKey(new Date())), -7 * 25 - 1));
