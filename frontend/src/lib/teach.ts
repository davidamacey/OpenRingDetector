import { api, unwrap, type BoxTeach } from '#lib/api/client.js';
import { toast } from '#lib/stores/toast.svelte.js';

/** Tells the server this box is, or is not, the subject, and says what it learned. */
export async function teach(
  subject: { uuid: string; name: string },
  detection: string,
  positive: boolean
): Promise<boolean> {
  try {
    const { matches } = await unwrap(
      api.POST('/api/subjects/{uuid}/examples', {
        params: { path: { uuid: subject.uuid } },
        body: { detection, positive },
      })
    );
    toast.success(
      positive
        ? `Learned ${subject.name}. Found in ${matches} picture${matches === 1 ? '' : 's'} so far; visits start from its next arrival.`
        : `Learned that this is not ${subject.name}.`
    );
    return true;
  } catch (err) {
    toast.error((err as Error).message);
    return false;
  }
}

/** A box the owner drew is around the subject. Says what the server learned. */
export async function teachBox(
  subject: { uuid: string; name: string },
  body: BoxTeach
): Promise<boolean> {
  try {
    const { matches } = await unwrap(
      api.POST('/api/subjects/{uuid}/examples/box', {
        params: { path: { uuid: subject.uuid } },
        body,
      })
    );
    toast.success(
      `Learned ${subject.name} from your box. Found in ${matches} picture${matches === 1 ? '' : 's'} so far.`
    );
    return true;
  } catch (err) {
    toast.error((err as Error).message);
    return false;
  }
}
