/**
 * The data the day bar draws, in the shapes of the plan's `GET /api/activity` and
 * `GET /api/activity/days` (docs/design/ux_audit_plan.md, section 6.1). Until those routes are
 * in the contract they are read from `GET /api/events` and `GET /api/visits`; the pages only see
 * these shapes, so moving to the new routes changes this file alone.
 */
import { api, unwrap, type CabinEvent, type Category, type Visit } from './api/client';
import { bounds, laneOf, shiftDay, toneOf, type StripBand, type StripMark } from './activity';
import { headline } from './events';

export interface Mark {
  uuid: string;
  at: string;
  category: Category;
  alert: boolean;
  headline: string;
  subjects: string[];
  has_poster: boolean;
  duration_s: number | null;
  /** Only in the list under the bar. */
  summary?: string | null;
}

export interface VisitSpan {
  uuid: string;
  subject: string;
  subject_uuid: string;
  arrived_at: string;
  departed_at: string | null;
  paid: boolean;
}

export interface DayActivity {
  day: string;
  starts_at: string;
  ends_at: string;
  marks: Mark[];
  marks_more: boolean;
  visits: VisitSpan[];
  counts: Partial<Record<Category, number>>;
  previous_day: string | null;
  next_day: string | null;
}

export interface DayCount {
  day: string;
  counts: Partial<Record<Category, number>>;
  visits: number;
}

/** As the plan's API: at most this many marks in a day. */
const MARKS_CAP = 500;
const PAGE = 100;

function toMark(e: CabinEvent): Mark {
  return {
    uuid: e.uuid,
    at: e.occurred_at,
    category: e.category,
    alert: e.alerts.length > 0,
    headline: headline(e),
    subjects: e.subjects,
    has_poster: e.has_poster,
    duration_s: e.duration_s,
    summary: e.summary,
  };
}

export function toSpan(v: Visit): VisitSpan {
  return {
    uuid: v.uuid,
    subject: v.subject,
    subject_uuid: v.subject_uuid,
    arrived_at: v.arrived_at,
    departed_at: v.departed_at,
    paid: v.paid_at !== null,
  };
}

export function stripMark(m: Mark): StripMark {
  return {
    uuid: m.uuid,
    at: m.at,
    lane: laneOf(m.category),
    tone: toneOf(m.category),
    headline: m.headline,
    poster: m.has_poster,
    href: `/events/${m.uuid}`,
  };
}

export function stripBand(v: VisitSpan): StripBand {
  return {
    uuid: v.uuid,
    from: v.arrived_at,
    to: v.departed_at,
    lane: 'known',
    label: v.subject,
    href: `/visits/${v.uuid}`,
  };
}

/** Clips between two instants, newest first, read a page at a time up to `cap`. */
async function clipsBetween(from: string, to: string, cap: number) {
  const items: CabinEvent[] = [];
  let cursor: string | undefined;
  do {
    const page = await unwrap(
      api.GET('/api/events', { params: { query: { from, to, cursor, limit: PAGE } } })
    );
    items.push(...page.items);
    cursor = page.next ?? undefined;
  } while (cursor && items.length < cap);
  return { items: items.slice(0, cap), more: Boolean(cursor) || items.length > cap };
}

/** Visits that overlap `start` to `end`: arrived before the end, not gone before the start. */
async function visitsDuring(start: string, end: string): Promise<VisitSpan[]> {
  // A visit is a day long at most in practice; a week back finds one still going.
  const from = new Date(Date.parse(start) - 7 * 86_400_000).toISOString();
  const page = await unwrap(api.GET('/api/visits', { params: { query: { from, limit: PAGE } } }));
  return page.items
    .filter((v) => v.arrived_at < end && (v.departed_at === null || v.departed_at >= start))
    .map(toSpan)
    .reverse();
}

function count(marks: Mark[]): Partial<Record<Category, number>> {
  const counts: Partial<Record<Category, number>> = {};
  for (const m of marks) counts[m.category] = (counts[m.category] ?? 0) + 1;
  return counts;
}

type HouseClock = { endOfDay: (key: string) => string; dayKey: (at: string) => string };

/** One house day: its marks oldest first, the visits in it, and the days either side. */
export async function loadDay(day: string, clock: HouseClock): Promise<DayActivity> {
  const { start, end } = bounds(day, (k) => clock.endOfDay(k));
  const [clips, visits, before] = await Promise.all([
    clipsBetween(start, end, MARKS_CAP),
    visitsDuring(start, end),
    unwrap(api.GET('/api/events', { params: { query: { to: start, limit: 1 } } })),
  ]);
  const marks = clips.items.map(toMark).reverse();
  return {
    day,
    starts_at: start,
    ends_at: end,
    marks,
    marks_more: clips.more,
    visits,
    counts: count(marks),
    previous_day: before.items[0] ? clock.dayKey(before.items[0].occurred_at) : null,
    next_day: Date.parse(end) < Date.now() ? shiftDay(day, 1) : null,
  };
}

/** The seven house days up to and including `last`, oldest first, read in one go. */
export async function loadWeek(last: string, clock: HouseClock): Promise<DayActivity[]> {
  const first = shiftDay(last, -6);
  const start = bounds(first, (k) => clock.endOfDay(k)).start;
  const end = clock.endOfDay(last);
  const [clips, visits] = await Promise.all([
    clipsBetween(start, end, MARKS_CAP * 4),
    visitsDuring(start, end),
  ]);
  const marks = clips.items.map(toMark).reverse();
  return Array.from({ length: 7 }, (_, i) => {
    const day = shiftDay(first, i);
    const b = bounds(day, (k) => clock.endOfDay(k));
    const own = marks.filter((m) => clock.dayKey(m.at) === day);
    return {
      day,
      starts_at: b.start,
      ends_at: b.end,
      marks: own,
      marks_more: clips.more,
      visits: visits.filter(
        (v) => v.arrived_at < b.end && (v.departed_at === null || v.departed_at >= b.start)
      ),
      counts: count(own),
      previous_day: null,
      next_day: null,
    };
  });
}

/** Clips per kind for each house day from `from` to `to`, both included, oldest first. */
export async function loadDays(from: string, to: string, clock: HouseClock): Promise<DayCount[]> {
  const start = bounds(from, (k) => clock.endOfDay(k)).start;
  const end = clock.endOfDay(to);
  const [clips, visits] = await Promise.all([
    clipsBetween(start, end, 2000),
    visitsDuring(start, end),
  ]);
  const days = new Map<string, DayCount>();
  for (let d = from; d <= to; d = shiftDay(d, 1)) days.set(d, { day: d, counts: {}, visits: 0 });
  for (const e of clips.items) {
    const c = days.get(clock.dayKey(e.occurred_at))?.counts;
    if (c) c[e.category] = (c[e.category] ?? 0) + 1;
  }
  for (const v of visits) {
    const d = days.get(clock.dayKey(v.arrived_at));
    if (d) d.visits += 1;
  }
  return [...days.values()];
}
