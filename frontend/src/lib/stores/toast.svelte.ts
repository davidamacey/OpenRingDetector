import { announce } from '#lib/announce.svelte.js';

export type ToastKind = 'success' | 'error' | 'info';

export interface ToastAction {
  label: string;
  run: () => void;
}

let nextId = 0;

class ToastStore {
  items = $state<{ id: number; kind: ToastKind; text: string; action?: ToastAction }[]>([]);

  #push(kind: ToastKind, text: string, action?: ToastAction): void {
    const id = ++nextId;
    this.items = [...this.items, { id, kind, text, action }];
    announce(text);
    setTimeout(() => this.dismiss(id), kind === 'error' || action ? 8000 : 4000);
  }

  dismiss(id: number): void {
    this.items = this.items.filter((t) => t.id !== id);
  }

  success = (text: string, action?: ToastAction) => this.#push('success', text, action);
  error = (text: string) => this.#push('error', text);
  info = (text: string) => this.#push('info', text);
}

export const toast = new ToastStore();
