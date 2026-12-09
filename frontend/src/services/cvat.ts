import { request } from './api'
import type { Cvat } from '../types/domain'

export const cvatApi = {
  send: (ids: string[]) => request<Record<string, Cvat>>('/web/cvat/send', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ids }),
  }),
}
