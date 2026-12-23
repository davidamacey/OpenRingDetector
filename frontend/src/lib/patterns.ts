/**
 * A subject's habits in plain sentences, its pay log by month, and the layout of its eight-week
 * strip. `statsFrom` stands in for the plan's `GET /api/subjects/{uuid}/stats` until the server
 * sends it, with the same rules (ring_detector/api/present.py `subject_stats`).
 */
import type { Visit } from './api/client';
import { clockHour, shiftDay } from './activity';
import { money, span, type Clock } from './format';

export interface MonthTotal {
  month: string;
  visits: number;
  paid_total: string;
  unpaid_total: string;
}

export interface SubjectStats {
  per_week: { week_start: string; visits: number }[];
  usual_weekdays: number[];
  usual_arrival: string | null;
  median_minutes: number | null;
  per_month: MonthTotal[];
}

/** Fewer visits say nothing about habits. */
const ENOUGH = 3;
const WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

/** 0 is Monday, as the server counts. */
const weekday = (day: string) => (new Date(`${day}T12:00:00Z`).getUTCDay() + 6) % 7;
export const mondayOf = (day: string) => shiftDay(day, -weekday(day));

function median(values: number[]): number | null {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

const pad = (n: number) => String(n).padStart(2, '0');

/** The habits of `weeks` weeks up to the one of `today`, from the visits, newest first. */
export function statsFrom(
  visits: Visit[],
  clock: Clock,
  weeks: number,
  today: string
): SubjectStats {
  const first = shiftDay(mondayOf(today), -7 * (weeks - 1));
  const perWeek = new Map<string, number>();
  for (let w = 0; w < weeks; w++) perWeek.set(shiftDay(first, 7 * w), 0);
  const months = new Map<string, { visits: number; paid: number; owed: number }>();
  const days = [0, 0, 0, 0, 0, 0, 0];
  const arrivals: number[] = [];
  const stays: number[] = [];
  const monthStart = `${first.slice(0, 7)}-01`;
  for (const v of visits) {
    const day = clock.dayKey(v.arrived_at);
    if (day < monthStart) continue;
    const m = months.get(day.slice(0, 7)) ?? { visits: 0, paid: 0, owed: 0 };
    m.visits += 1;
    if (v.paid_at) m.paid += Number(v.amount ?? 0);
    else if (v.payment_due) m.owed += Number(v.amount ?? 0);
    months.set(day.slice(0, 7), m);
    if (day < first) continue;
    const week = mondayOf(day);
    perWeek.set(week, (perWeek.get(week) ?? 0) + 1);
    days[weekday(day)] += 1;
    const { hour, minute } = clockHour(clock.time(v.arrived_at));
    arrivals.push(hour * 60 + minute);
    if (v.departed_at && v.departed_at > v.arrived_at)
      stays.push((Date.parse(v.departed_at) - Date.parse(v.arrived_at)) / 60_000);
  }
  const enough = arrivals.length >= ENOUGH;
  const most = Math.max(...days);
  const arrival = enough ? median(arrivals) : null;
  const stay = enough ? median(stays) : null;
  return {
    per_week: [...perWeek].map(([week_start, n]) => ({ week_start, visits: n })),
    usual_weekdays: enough ? days.flatMap((n, d) => (n >= Math.max(2, most / 2) ? [d] : [])) : [],
    usual_arrival:
      arrival === null ? null : `${pad(Math.floor(arrival / 60))}:${pad(Math.floor(arrival % 60))}`,
    median_minutes: stay === null ? null : Math.round(stay),
    per_month: [...months]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([month, m]) => ({
        month: `${month}-01`,
        visits: m.visits,
        paid_total: m.paid.toFixed(2),
        unpaid_total: m.owed.toFixed(2),
      })),
  };
}

const and = (items: string[]) =>
  items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items.at(-1)}`;

/** "10 AM", "10:15 AM": an "HH:MM" to the nearest quarter hour. */
export function arrivalLabel(hhmm: string): string {
  const [h, m] = hhmm.split(':').map(Number);
  const q = Math.round((h * 60 + m) / 15) * 15;
  const hour = Math.floor(q / 60) % 24;
  const minute = q % 60;
  const twelve = hour % 12 || 12;
  return `${twelve}${minute ? `:${pad(minute)}` : ''} ${hour < 12 ? 'AM' : 'PM'}`;
}

/** A stay to five minutes, or to a quarter hour once it is an hour or more. */
export function stayLabel(minutes: number): string {
  const unit = minutes >= 60 ? 15 : 5;
  return span(Math.max(unit, Math.round(minutes / unit) * unit));
}

/** The habits in plain sentences; none under three visits. */
export function sentences(stats: SubjectStats): string[] {
  const total = stats.per_week.reduce((n, w) => n + w.visits, 0);
  if (total < ENOUGH) return [];
  const out: string[] = [];
  if (stats.usual_weekdays.length)
    out.push(`Usually ${and(stats.usual_weekdays.map((d) => WEEKDAYS[d]))}`);
  if (stats.usual_arrival) out.push(`Arrives around ${arrivalLabel(stats.usual_arrival)}`);
  if (stats.median_minutes) out.push(`Stays about ${stayLabel(stats.median_minutes)}`);
  const recent = stats.per_week.slice(-4).reduce((n, w) => n + w.visits, 0);
  out.push(`${recent} ${recent === 1 ? 'visit' : 'visits'} in the last 4 weeks`);
  return out;
}

const monthName = (month: string, year = false) =>
  new Intl.DateTimeFormat('en-US', {
    timeZone: 'UTC',
    month: 'long',
    ...(year ? { year: 'numeric' } : {}),
  }).format(new Date(`${month.slice(0, 7)}-15T12:00:00Z`));

/** "Paid $600.00 in November, $150.00 to pay" */
export function paySentence(months: MonthTotal[]): string {
  const paid = months.findLast((m) => Number(m.paid_total) > 0);
  const owed = months.reduce((n, m) => n + Number(m.unpaid_total), 0);
  const parts = [];
  if (paid) parts.push(`Paid ${money(paid.paid_total)} in ${monthName(paid.month)}`);
  if (owed) parts.push(`${money(owed)} to pay`);
  return parts.join(', ');
}

export interface MonthGroup {
  month: string;
  label: string;
  visits: Visit[];
  count: number;
  paid: number;
  owed: number;
}

/** The pay log's rows by month at the house, newest first, with the month's totals. */
export function monthGroups(rows: Visit[], clock: Clock, totals: MonthTotal[]): MonthGroup[] {
  const groups = new Map<string, MonthGroup>();
  for (const v of rows) {
    const month = clock.dayKey(v.arrived_at).slice(0, 7);
    const g = groups.get(month) ?? {
      month,
      label: monthName(month, true),
      visits: [],
      count: 0,
      paid: 0,
      owed: 0,
    };
    g.visits.push(v);
    g.count += 1;
    if (v.paid_at) g.paid += Number(v.amount ?? 0);
    else if (v.payment_due) g.owed += Number(v.amount ?? 0);
    groups.set(month, g);
  }
  return [...groups.values()].map((g) => {
    const sent = totals.find((t) => t.month.startsWith(g.month));
    return sent
      ? {
          ...g,
          count: sent.visits,
          paid: Number(sent.paid_total),
          owed: Number(sent.unpaid_total),
        }
      : g;
  });
}

/** The part of a day the strip shows, in minutes after midnight: 6 AM to 10 PM. */
const FROM = 6 * 60;
const TO = 22 * 60;

export interface HistoryDay {
  day: string;
  future: boolean;
  bands: { uuid: string; left: number; width: number }[];
}

/** Minutes after midnight at the house; the day's own ends are 0 and a whole day. */
function minuteOf(at: number, start: number, end: number, clock: Clock): number {
  if (at <= start) return 0;
  if (at >= end) return 24 * 60;
  const { hour, minute } = clockHour(clock.time(new Date(at)));
  return hour * 60 + minute;
}

/**
 * `weeks` rows of seven days, the week of `today` on top and Monday first. Each day holds its
 * stays as bands, shares of the 6 AM to 10 PM window; a stay over midnight is on both days.
 */
export function historyGrid(
  visits: Pick<Visit, 'uuid' | 'arrived_at' | 'departed_at'>[],
  clock: Clock,
  weeks: number,
  today: string,
  now = new Date()
): { week: string; days: HistoryDay[] }[] {
  const top = mondayOf(today);
  const first = shiftDay(top, -7 * (weeks - 1));
  // Each day's end once, oldest first: a day after the last end, unless the clocks changed.
  const ends = new Map<string, number>();
  let end = Date.parse(clock.endOfDay(shiftDay(first, -1)));
  ends.set(shiftDay(first, -1), end);
  for (let day = first; day <= shiftDay(top, 6); day = shiftDay(day, 1)) {
    const guess = end + 86_400_000;
    const fits = clock.dayKey(new Date(guess - 1)) === day && clock.dayKey(new Date(guess)) > day;
    end = fits ? guess : Date.parse(clock.endOfDay(day));
    ends.set(day, end);
  }
  return Array.from({ length: weeks }, (_, w) => {
    const week = shiftDay(top, -7 * w);
    const days = Array.from({ length: 7 }, (_, d) => {
      const day = shiftDay(week, d);
      const start = ends.get(shiftDay(day, -1))!;
      const end = ends.get(day)!;
      const bands = visits.flatMap((v) => {
        const from = Date.parse(v.arrived_at);
        const to = v.departed_at ? Date.parse(v.departed_at) : now.getTime();
        if (from >= end || to < start) return [];
        const clamp = (m: number) => (Math.min(TO, Math.max(FROM, m)) - FROM) / (TO - FROM);
        const left = clamp(minuteOf(from, start, end, clock));
        const right = clamp(minuteOf(to, start, end, clock));
        return [{ uuid: v.uuid, left, width: right - left }];
      });
      return { day, future: day > today, bands };
    });
    return { week, days };
  });
}
