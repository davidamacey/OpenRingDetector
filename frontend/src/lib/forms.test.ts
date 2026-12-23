import { describe, expect, it } from 'vitest';
import { amount } from './forms';

describe('a money field', () => {
  it('sends no amount when the field was cleared', () => {
    expect(amount(null)).toBeNull();
    expect(amount('')).toBeNull();
  });

  it('sends the amount as text', () => {
    expect(amount(150)).toBe('150');
    expect(amount('150.00')).toBe('150.00');
    expect(amount(0)).toBe('0');
  });
});
