import React from 'react';
import { cn } from './utils';

export interface GlassPanelProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: 'default' | 'subtle' | 'dense';
  interactive?: boolean;
  highlightTop?: boolean;
}

export const GlassPanel = React.forwardRef<HTMLDivElement, GlassPanelProps>(
  (
    {
      variant = 'default',
      interactive = false,
      highlightTop = true,
      className,
      children,
      ...props
    },
    ref
  ) => {
    const variantClasses = {
      default: 'bg-surface backdrop-blur-[24px] shadow-glass',
      subtle: 'bg-surface-subtle backdrop-blur-[24px] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]',
      dense: 'bg-surface-code backdrop-blur-[24px] shadow-code-inset',
    }[variant];

    return (
      <div
        ref={ref}
        className={cn(
          'relative rounded-[16px] border border-hairline overflow-hidden',
          variantClasses,
          interactive &&
            'transition-[background-color,border-color,box-shadow] duration-300 ease-titanium hover:bg-surface-hover hover:border-hairline-strong hover:shadow-glass-hover',
          className
        )}
        {...props}
      >
        {highlightTop && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute top-0 inset-x-0 h-px bg-gradient-to-r from-transparent via-white/[0.16] to-transparent"
          />
        )}
        {children}
      </div>
    );
  }
);

GlassPanel.displayName = 'GlassPanel';
