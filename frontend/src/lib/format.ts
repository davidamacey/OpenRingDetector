/** Times are shown on the clock of the house, wherever the reader is. */
export class Clock {
  #zone: string;
  constructor(zone: string) {
    this.#zone = zone;
  }

  #format(at: string | Date, options: Intl.DateTimeFormatOptions): string {
    return new Intl.DateTimeFormat('en-US', { timeZone: this.#zone, ...options }).format(
      new Date(at)
    );
  }

  time(at: string | Date): string {
    return this.#format(at, { hour: 'numeric', minute: '2-digit' });
  }

  /** Sortable key of the day at the house: 2026-01-31. */
  dayKey(at: string | Date): string {
    return new Intl.DateTimeFormat('en-CA', { timeZone: this.#zone }).format(new Date(at));
  }

  /** The instant that day ends at the house, daylight saving included. */
  endOfDay(key: string): string {
    const at = new Date(`${key}T00:00:00Z`);
    at.setTime(at.getTime() - 86_400_000);
    while (this.dayKey(at) <= key) at.setTime(at.getTime() + 15 * 60_000);
    return at.toISOString();
  }

  day(at: string | Date, now = new Date()): string {
    const key = this.dayKey(at);
    if (key === this.dayKey(now)) return 'Today';
    if (key === this.dayKey(new Date(now.getTime() - 86_400_000))) return 'Yesterday';
    const sameYear = key.slice(0, 4) === this.dayKey(now).slice(0, 4);
    return this.#format(at, {
      weekday: 'long',
      month: 'long',
      day: 'numeric',
      ...(sameYear ? {} : { year: 'numeric' }),
    });
  }

  /** "Wed, Dec 23", with the year when it is not this one. */
  date(at: string | Date, now = new Date()): string {
    const thisYear = this.dayKey(at).slice(0, 4) === this.dayKey(now).slice(0, 4);
    return this.#format(at, {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      ...(thisYear ? {} : { year: 'numeric' }),
    });
  }

  when(at: string | Date, now = new Date()): string {
    const day = this.day(at, now);
    if (!day.includes(',')) return `${day}, ${this.time(at)}`;
    return `${this.date(at, now)}, ${this.time(at)}`;
  }

  /** The end of something that began at `start`: the time, and the day if that is another one. */
  until(start: string | Date, end: string | Date, now = new Date()): string {
    return this.dayKey(start) === this.dayKey(end) ? this.time(end) : this.when(end, now);
  }
}

export function ago(at: string | Date, now = new Date()): string {
  const minutes = Math.floor((now.getTime() - new Date(at).getTime()) / 60_000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return `${hours} h ago`;
  return `${Math.floor(hours / 24)} days ago`;
}

export function span(minutes: number): string {
  if (minutes < 1) return 'under a minute';
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (!h) return `${m} min`;
  return m ? `${h} h ${m} min` : `${h} h`;
}

export function money(amount: string | number | null | undefined): string {
  if (amount === null || amount === undefined) return '';
  return new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(
    Number(amount)
  );
}

export function bytes(n: number): string {
  return n < 1e9 ? `${Math.round(n / 1e6)} MB` : `${(n / 1e9).toFixed(1)} GB`;
}

/** "2 people, 1 car" */
export function things(labels: Record<string, number>): string {
  const plural: Record<string, string> = {
    person: 'people',
    deer: 'deer',
    bus: 'buses',
    fox: 'foxes',
  };
  return Object.entries(labels)
    .sort((a, b) => b[1] - a[1])
    .map(([label, n]) => `${n} ${n === 1 ? label : (plural[label] ?? `${label}s`)}`)
    .join(', ');
}

/** "84 ms", "1.2 s" */
export function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}
