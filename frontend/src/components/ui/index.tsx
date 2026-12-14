import { Slot } from '@radix-ui/react-slot'
import { cva } from 'class-variance-authority'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

const buttonVariants = cva('btn', {
  variants: {
    variant: {
      primary: 'btn-primary',
      outline: 'btn-outline',
      ghost: 'btn-ghost',
    },
    size: {
      default: '',
      sm: 'btn-sm',
      icon: 'btn-icon',
    },
  },
  defaultVariants: {
    variant: 'outline',
    size: 'default',
  },
})

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  asChild?: boolean
  variant?: 'primary' | 'outline' | 'ghost'
  size?: 'default' | 'sm' | 'icon'
}

export function Button({
  asChild,
  variant,
  size,
  className,
  type = 'button',
  ...props
}: ButtonProps) {
  const Component = asChild ? Slot : 'button'
  return (
    <Component
      type={asChild ? undefined : type}
      className={buttonVariants({ variant, size, className })}
      {...props}
    />
  )
}

export type Tone = 'neutral' | 'green' | 'amber' | 'red' | 'blue' | 'purple'

export function Badge({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: ReactNode
  tone?: Tone
  className?: string
}) {
  return <span className={`badge tone-${tone} ${className}`.trim()}>{children}</span>
}

export function Card({
  title,
  subtitle,
  aside,
  children,
  className = '',
}: {
  title?: string
  subtitle?: string
  aside?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`card ${className}`.trim()}>
      {(title || aside) && (
        <header className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {aside && <div className="card-aside">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function PageHeader({
  eyebrow,
  title,
  subtitle,
  action,
}: {
  eyebrow?: string
  title: string
  subtitle: string
  action?: ReactNode
}) {
  return (
    <div className="page-header">
      <div className="page-header-copy">
        {eyebrow && <span className="page-eyebrow">{eyebrow}</span>}
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      {action && <div className="page-header-action">{action}</div>}
    </div>
  )
}
