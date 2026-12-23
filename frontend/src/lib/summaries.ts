/** The days told by the server, and the clips still waiting to be told. */
import { shiftDay } from './activity';
import { api, unwrap, type EventDetail, type LlmProvider, type Summary } from './api/client';

/** The server answers at most this many days at once. */
const MAX_DAYS = 92;

/** As few spans as cover these house days, newest first. */
export function ranges(days: string[]): { from: string; to: string }[] {
  const out: { from: string; to: string }[] = [];
  for (const day of [...days].sort().reverse()) {
    const last = out.at(-1);
    if (last && day >= shiftDay(last.to, 1 - MAX_DAYS)) last.from = day;
    else out.push({ from: day, to: day });
  }
  return out;
}

/** The summaries of these house days, by day. */
export async function loadSummaries(days: string[]): Promise<Map<string, Summary>> {
  const lists = await Promise.all(
    ranges(days).map((query) => unwrap(api.GET('/api/summaries', { params: { query } })))
  );
  return new Map(lists.flat().map((s) => [s.day, s]));
}

type Clip = Pick<EventDetail, 'status' | 'describe_status'>;
type Describer = 'off' | 'ok' | 'waiting' | undefined;

/** The clip is ready but the model that describes it does not answer. */
export function describingHeld(clip: Clip, describer: Describer): boolean {
  return clip.status !== 'pending' && clip.describe_status === 'pending' && describer === 'waiting';
}

/** How often to read the clip again; 0 when nothing more is to come. */
export function pollSeconds(clip: Clip | undefined, describer: Describer): number {
  if (!clip || (clip.status !== 'pending' && clip.describe_status !== 'pending')) return 0;
  return describingHeld(clip, describer) ? 30 : 4;
}

const CLOUD = { claude: 'Anthropic', openai: 'OpenAI' } as const;

/** Who outside the house may be sent the pictures. */
export function cloudSenders(
  providers: Pick<LlmProvider, 'name' | 'enabled' | 'set_up'>[]
): string[] {
  return providers.flatMap((p) =>
    p.name !== 'local' && p.enabled && p.set_up ? [CLOUD[p.name]] : []
  );
}

export function olderLabel(clips: number): string {
  return `Describe ${clips} older ${clips === 1 ? 'clip' : 'clips'}`;
}
