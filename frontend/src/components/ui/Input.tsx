import React, { useId } from 'react';
import { cn } from './utils';

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  hint?: string;
  error?: string;
  mono?: boolean;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ label, hint, error, mono = false, className, id, ...props }, ref) => {
    const autoId = useId();
    const inputId = id || autoId;

    return (
      <div className="space-y-1.5">
        {label && (
          <label
            htmlFor={inputId}
            className="block text-[13px] font-medium text-ink tracking-tight"
          >
            {label}
          </label>
        )}

        <input
          ref={ref}
          id={inputId}
          className={cn(
            'w-full h-11 px-3.5 rounded-xl bg-surface-input border text-[15px] text-ink placeholder:text-placeholder transition-[border-color,box-shadow] duration-200 ease-titanium focus-visible:outline-none disabled:opacity-50 disabled:cursor-not-allowed',
            mono && 'font-mono text-[14px]',
            error
              ? 'border-error focus-visible:border-error focus-visible:ring-2 focus-visible:ring-error/45'
              : 'border-input-border hover:border-white/40 focus-visible:border-accent focus-visible:ring-2 focus-visible:ring-accent/45',
            className
          )}
          aria-invalid={error ? 'true' : undefined}
          {...props}
        />

        {error ? (
          <p className="text-[13px] text-error">{error}</p>
        ) : hint ? (
          <p className="text-[13px] text-muted">{hint}</p>
        ) : null}
      </div>
    );
  }
);

Input.displayName = 'Input';
