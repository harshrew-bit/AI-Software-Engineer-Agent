import React, { useId } from 'react';
import { cn } from './utils';

export interface TextareaProps extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
  hint?: string;
  error?: string;
  mono?: boolean;
  showCount?: boolean;
}

export const Textarea = React.forwardRef<HTMLTextAreaElement, TextareaProps>(
  (
    {
      label,
      hint,
      error,
      mono = false,
      showCount = false,
      maxLength,
      value,
      className,
      id,
      rows = 4,
      ...props
    },
    ref
  ) => {
    const autoId = useId();
    const textareaId = id || autoId;
    const currentLen = typeof value === 'string' ? value.length : 0;

    return (
      <div className="space-y-1.5">
        {(label || (showCount && maxLength !== undefined)) && (
          <div className="flex items-center justify-between gap-2">
            {label && (
              <label
                htmlFor={textareaId}
                className="block text-[13px] font-medium text-ink tracking-tight"
              >
                {label}
              </label>
            )}
            {showCount && maxLength !== undefined && (
              <span className="text-[13px] font-mono text-muted">
                {currentLen} / {maxLength}
              </span>
            )}
          </div>
        )}

        <textarea
          ref={ref}
          id={textareaId}
          rows={rows}
          maxLength={maxLength}
          value={value}
          className={cn(
            'w-full px-3.5 py-3 rounded-xl bg-surface-input border text-[15px] leading-relaxed text-ink placeholder:text-placeholder transition-[border-color,box-shadow] duration-200 ease-titanium focus-visible:outline-none disabled:opacity-50 disabled:cursor-not-allowed resize-y',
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

Textarea.displayName = 'Textarea';
