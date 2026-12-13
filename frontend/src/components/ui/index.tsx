import { Slot } from '@radix-ui/react-slot'
import { cva } from 'class-variance-authority'
import { AlertCircle, CircleHelp, Inbox, RotateCw } from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

const button = cva('button', { variants: { variant: { default: 'button-primary', outline: 'button-outline', ghost: 'button-ghost' }, size: { default: '', sm: 'button-sm', icon: 'button-icon' } }, defaultVariants: { variant: 'outline', size: 'default' } })
export function Button({ asChild, variant, size, className, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { asChild?: boolean; variant?: 'default' | 'outline' | 'ghost'; size?: 'default' | 'sm' | 'icon' }) {
  const Component = asChild ? Slot : 'button'
  return <Component className={button({ variant, size, className })} {...props} />
}
export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: string }) {
  return <span className={'badge tone-' + tone.toLowerCase()}>{children}</span>
}
export function Info({ text }: { text: string }) {
  return <span className="hint" tabIndex={0} aria-label={text}><CircleHelp size={14} /><span role="tooltip">{text}</span></span>
}
export function Panel({ title, subtitle, aside, children, className = '' }: { title: string; subtitle?: string; aside?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}>
    <header className="panel-head"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{aside}</header>
    {children}
  </section>
}
export function State({ title, description, retry }: { title: string; description?: string; retry?: () => void }) {
  const Icon = retry ? AlertCircle : Inbox
  return <div className="empty"><Icon size={22} /><strong>{title}</strong>{description && <p>{description}</p>}{retry && <Button onClick={retry}><RotateCw size={14} /> Thử lại</Button>}</div>
}
export function Loading() { return <div className="loading" role="status" aria-label="Đang tải"><i /><div><i /><i /></div><i /></div> }
export function PageHeader({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) {
  return <div className="page-header"><div><h1>{title}</h1><p>{subtitle}</p></div>{action}</div>
}
