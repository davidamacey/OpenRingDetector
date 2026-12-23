/** The component's markup, rendered without a browser; its behaviour is in drawing.test.ts. */
import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import DrawSurface from './DrawSurface.svelte';

const props = {
  src: '/api/frames/a',
  alt: 'Porch camera',
  label: 'Draw an area',
  ondone: () => {},
};

describe('the drawing surface', () => {
  it('can be reached and used with the keyboard, and says how', () => {
    const { body } = render(DrawSurface, { props: { ...props, mode: 'polygon' } });
    // A native button: focusable and operable without any added role.
    expect(body).toContain('<button type="button"');
    expect(body).toContain('aria-label="Draw an area"');
    const help = /aria-describedby="([^"]+)"/.exec(body)?.[1];
    expect(body).toContain(`id="${help}"`);
    expect(body).toMatch(/arrow keys/);
    expect(body).toMatch(/Enter/);
    expect(body).toContain('Finish area');
  });

  it('asks for two corners of a box and needs no finish button', () => {
    const { body } = render(DrawSurface, { props: { ...props, mode: 'box' } });
    expect(body).toMatch(/opposite corner/);
    expect(body).not.toContain('Finish area');
  });

  it('draws the shapes it is given, each with its name', () => {
    const shape = {
      points: [
        [0.1, 0.2],
        [0.4, 0.2],
        [0.4, 0.9],
      ] as [number, number][],
      tone: 'parking' as const,
      label: '1',
    };
    const { body } = render(DrawSurface, {
      props: { ...props, mode: 'polygon', shapes: [shape] },
    });
    expect(body).toContain('points="0.1,0.2 0.4,0.2 0.4,0.9"');
    expect(body).toContain('left:10%;top:20%');
  });
});
