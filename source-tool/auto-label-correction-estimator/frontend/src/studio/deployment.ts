// Build-time switch for the public online demo: `VITE_ALCE_PUBLIC_DEMO=true npm run build`.
// The public server holds no BDD100K images (their redistribution terms are not verified), so the
// BDD100K sample batch and sample images are hidden; visitors analyse their own uploads only.
// Visitors share one site password, so each browser lists only the batches it created; batch ids
// are random and the server refuses the full batch list to everyone but the administrator.
export const PUBLIC_DEMO = import.meta.env.VITE_ALCE_PUBLIC_DEMO === 'true'

const OWN_BATCHES_KEY = 'alce-own-batches'

export function ownBatchIds(): string[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(OWN_BATCHES_KEY) ?? '[]')
    return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
  } catch {
    return []
  }
}

export function rememberOwnBatch(batchId: string): void {
  const ids = ownBatchIds().filter(item => item !== batchId)
  localStorage.setItem(OWN_BATCHES_KEY, JSON.stringify([batchId, ...ids].slice(0, 50)))
}
