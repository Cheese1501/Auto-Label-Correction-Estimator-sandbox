import { request } from './api'
import type { Route } from '../types/domain'

export type JevSignal = 'p_missing' | 'p_many_missing' | 'p_delete' | 'p_resize' | 'p_relabel' | 'p_bad'

export type JevReview = {
  scores: Record<JevSignal, number | null>
  routeScores: Record<Route, number | null>
  proposedRoute: Route | null
  reviewId: string
  model: string
  latencyMs: number | null
  fromCache: boolean
  sentImage: boolean
  manyMissingThreshold: number
}

export const reviewWithJev = (imageId: string) => request<JevReview>('/web/jev/' + encodeURIComponent(imageId), {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ confirmed: true }),
})

export const chooseJevRoute = (imageId: string, reviewId: string | null) =>
  request<{ route: Route; routingSource: 'jev' | 'base' }>('/web/jev/' + encodeURIComponent(imageId) + '/route', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ review_id: reviewId }),
  })
