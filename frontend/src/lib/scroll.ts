/** Brings an item into the middle of a sideways scroller without moving the page. */
export function centre(item: HTMLElement | null | undefined): void {
  const box = item?.offsetParent;
  if (!item || !box) return;
  box.scrollLeft = item.offsetLeft - (box.clientWidth - item.offsetWidth) / 2;
}
