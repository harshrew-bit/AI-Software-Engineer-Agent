import React from 'react';
import { cn } from './utils';

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'neutral' | 'accent' | 'success' | 'error';
  size?: 'sm' | 'md';
  mono?: boolean;
}

const variantClasses: Record<NonNullable<BadgeProps['variant']>, string> = {
  neutral: 'bg-white/[0.08] text-muted border-hairline',
  accent: 'bg-accent/15 text-accent border-accent/35',
  success: 'bg-success/15 text-success border-success/35',
  error: 'bg-error/15 text-error border-error/35',
};

const sizeClasses: Record<NonNullable<BadgeProps['size']>, string> = {
  sm: 'px-2.5 py-1 text-[13px]',
  md: 'px-3 py-1 text-[13px]',
};

export const Badge: React.FC<BadgeProps> = ({
  variant = 'neutral',
  size = 'md',
  mono = false,
  className,
  children,
  ...props
}) => {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border font-medium leading-none whitespace-nowrap',
        variantClasses[variant],
        sizeClasses[size],
        mono && 'font-mono',
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
};
