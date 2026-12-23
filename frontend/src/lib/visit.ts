/** How one stay is told: its state, its times, the bar around it and its notes. */
import type { Visit } from './api/client';
import { shiftDay } from './activity';
import type { VisitSpan } from './activityData';
import { money, span, type Clock } from './format';
import { mondayOf } from './patterns';

export interface VisitState {
  key: 'here' | 'to-pay' | 'paid' | 'history' | 'ended';
  label: string;
  chip: string;
}

const ENDED = {
  seen_leaving: 'Seen leaving',
  gone: 'No longer there',
  timeout: 'Not seen again',
  manual: 'Ended by you',
};

export function visitState(v: Visit, clock: Clock, now = new Date()): VisitState {
  if (!v.departed_at) return { key: 'here', label: 'There now', chip: 'chip-success' };
  if (v.paid_at) {
    const amount = v.amount ? `, ${money(v.amount)}` : '';
    return { key: 'paid', label: `Paid ${clock.date(v.paid_at, now)}${amount}`, chip: '' };
  }
  if (v.payment_due)
    return {
      key: 'to-pay',
      label: v.amount ? `To pay ${money(v.amount)}` : 'To pay',
      chip: 'chip-warn',
    };
  if (v.from_history) return { key: 'history', label: 'Record only, found in old clips', chip: '' };
  return {
    key: 'ended',
    label: v.departure_reason ? ENDED[v.departure_reason] : 'Ended',
    chip: '',
  };
}

/** "Tue, Dec 22 · arrived 10:02 AM · left 1:40 PM · 3 h 38 min · Side" */
export function timesLine(v: Visit, clock: Clock, now = new Date()): string {
  const parts = [clock.date(v.arrived_at, now)];
  if (v.from_history && v.departed_at === v.arrived_at) {
    parts.push(`seen ${clock.time(v.arrived_at)}`);
  } else if (!v.departed_at) {
    const minutes = Math.floor((now.getTime() - Date.parse(v.arrived_at)) / 60_000);
    parts.push(`arrived ${clock.time(v.arrived_at)}`, 'still here', `${span(minutes)} so far`);
  } else {
    const unseen =
      v.from_history || v.departure_reason === 'gone' || v.departure_reason === 'timeout';
    const end = clock.until(v.arrived_at, v.departed_at, now);
    parts.push(`arrived ${clock.time(v.arrived_at)}`, `${unseen ? 'last seen' : 'left'} ${end}`);
    if (v.minutes) parts.push(span(v.minutes));
  }
  parts.push(v.camera);
  return parts.join(' · ');
}

const HOUR = 3_600_000;

/** The stretch of the day the stay bar shows: the stay and two hours either side, six at least. */
export function stayWindow(arrived: string, departed: string | null, now = new Date()) {
  let start = Date.parse(arrived) - 2 * HOUR;
  let end = (departed ? Date.parse(departed) : now.getTime()) + 2 * HOUR;
  const short = 6 * HOUR - (end - start);
  if (short > 0) {
    start -= short / 2;
    end += short / 2;
  }
  // Whole hours, so the hour marks fall on the bar. Zones off the hour by 30 or 45 minutes
  // still get the stay; their marks only shift.
  start = Math.floor(start / HOUR) * HOUR;
  end = Math.ceil(end / HOUR) * HOUR;
  return { start: new Date(start).toISOString(), end: new Date(end).toISOString() };
}

/** In a list newest first: the older item before this one and the newer one after it. */
export function neighbours(list: { uuid: string }[], uuid: string) {
  const at = list.findIndex((v) => v.uuid === uuid);
  if (at < 0) return { previous: null, next: null };
  return { previous: list[at + 1]?.uuid ?? null, next: list[at - 1]?.uuid ?? null };
}

/**
 * The clips just before and after one, on the same house day. `older` and `newer` are lists
 * newest first that end, or begin, at the clip itself.
 */
export function closestClips(
  uuid: string,
  at: string,
  older: { uuid: string; occurred_at: string }[],
  newer: { uuid: string; occurred_at: string }[],
  clock: Clock
) {
  const day = clock.dayKey(at);
  const same = (c: { uuid: string; occurred_at: string }) =>
    c.uuid !== uuid && clock.dayKey(c.occurred_at) === day;
  return {
    previous: older.find(same)?.uuid ?? null,
    next: newer.filter(same).at(-1)?.uuid ?? null,
  };
}

/** "Part of Housekeeper's visit, Today, 10:02 AM to 1:40 PM" */
export function partOf(v: VisitSpan, clock: Clock, now = new Date()): string {
  const from = clock.when(v.arrived_at, now);
  const when = !v.departed_at
    ? `since ${from}`
    : v.departed_at === v.arrived_at
      ? `seen ${from}`
      : `${from} to ${clock.until(v.arrived_at, v.departed_at, now)}`;
  return `Part of ${v.subject}'s visit, ${when}`;
}

/**
 * Notes as they are typed: saved a moment after the typing stops, or at once on leaving the
 * field, and only when the text changed since the last save.
 */
export class NotesDraft {
  #saved: string;
  #text: string;
  #timer: ReturnType<typeof setTimeout> | undefined;
  #save: (text: string) => Promise<void>;
  #wait: number;

  constructor(saved: string, save: (text: string) => Promise<void>, wait = 1500) {
    this.#saved = this.#text = saved;
    this.#save = save;
    this.#wait = wait;
  }

  change(text: string) {
    this.#text = text;
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => void this.flush().catch(() => {}), this.#wait);
  }

  /** Saves now if the text changed. A failed save throws and keeps the text for the next try. */
  async flush(): Promise<void> {
    clearTimeout(this.#timer);
    const text = this.#text;
    if (text === this.#saved) return;
    await this.#save(text);
    this.#saved = text;
  }
}

/** A list newest first, in the weeks the visits began: "This week", "Week of Nov 30". */
export function weekGroups(visits: Visit[], clock: Clock, now = new Date()) {
  const thisWeek = mondayOf(clock.dayKey(now));
  const groups: { week: string; label: string; visits: Visit[] }[] = [];
  for (const v of visits) {
    const week = mondayOf(clock.dayKey(v.arrived_at));
    let g = groups.at(-1);
    if (g?.week !== week) {
      const label =
        week === thisWeek
          ? 'This week'
          : week === shiftDay(thisWeek, -7)
            ? 'Last week'
            : `Week of ${weekStart(week, thisWeek)}`;
      groups.push((g = { week, label, visits: [] }));
    }
    g.visits.push(v);
  }
  return groups;
}

function weekStart(week: string, thisWeek: string): string {
  return new Intl.DateTimeFormat('en-US', {
    timeZone: 'UTC',
    month: 'short',
    day: 'numeric',
    ...(week.slice(0, 4) === thisWeek.slice(0, 4) ? {} : { year: 'numeric' }),
  }).format(new Date(`${week}T12:00:00Z`));
}
