/**
 * A money field as the API takes it: a cleared number input gives `null` or '', and both mean
 * no amount.
 */
export function amount(value: string | number | null | undefined): string | null {
  return value === null || value === undefined || value === '' ? null : String(value);
}
