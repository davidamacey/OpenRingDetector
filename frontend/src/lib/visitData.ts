/** The reads of the Visit and subject pages that are more than one call. */
import { api, unwrap, type Visit } from './api/client';
import type { components } from './api/types';
import { shiftDay } from './activity';
import type { Clock } from './format';
import { mondayOf } from './patterns';

export type VisitDetail = components['schemas']['VisitDetail'];
export type VisitClip = components['schemas']['VisitClip'];
export type SubjectStats = components['schemas']['SubjectStats'];
export type MonthTotal = components['schemas']['MonthTotal'];

/** Enough pages for six months of a cleaner who comes daily. */
const PAGES = 5;

/** A subject's visits since `from`, newest first. */
export async function loadSubjectVisits(subject: string, from: string): Promise<Visit[]> {
  const items: Visit[] = [];
  let cursor: string | undefined;
  for (let n = 0; n < PAGES; n++) {
    const query = { subject, from, cursor, limit: 100 };
    const page = await unwrap(api.GET('/api/visits', { params: { query } }));
    items.push(...page.items);
    cursor = page.next ?? undefined;
    if (!cursor) break;
  }
  return items;
}

/** When the 26 weeks the subject page can show begin: the start of a Monday at the house. */
export const historyFrom = (clock: Clock) =>
  clock.endOfDay(shiftDay(mondayOf(clock.dayKey(new Date())), -7 * 25 - 1));
