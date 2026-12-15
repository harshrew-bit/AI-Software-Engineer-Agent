import React, { useId, useState } from 'react';
import { motion } from 'framer-motion';
import { cn } from './utils';

export interface TabItem {
  id: string;
  label: string;
  badge?: React.ReactNode;
  disabled?: boolean;
}

export interface TabsProps {
  items: TabItem[];
  value?: string;
  defaultValue?: string;
  onChange?: (id: string) => void;
  className?: string;
}

export const Tabs: React.FC<TabsProps> = ({
  items,
  value,
  defaultValue,
  onChange,
  className,
}) => {
  const layoutGroupId = useId();
  const [internalValue, setInternalValue] = useState<string>(
    defaultValue ?? items[0]?.id ?? ''
  );
  const activeId = value !== undefined ? value : internalValue;

  const handleSelect = (id: string, disabled?: boolean) => {
    if (disabled) return;
    if (value === undefined) {
      setInternalValue(id);
    }
    onChange?.(id);
  };

  return (
    <div
      role="tablist"
      className={cn(
        'inline-flex items-center gap-1 p-1 rounded-xl bg-surface-subtle backdrop-blur-[24px] border border-hairline overflow-x-auto max-w-full',
        className
      )}
    >
      {items.map((item) => {
        const isActive = item.id === activeId;
        return (
          <button
            key={item.id}
            role="tab"
            type="button"
            aria-selected={isActive}
            disabled={item.disabled}
            onClick={() => handleSelect(item.id, item.disabled)}
            className={cn(
              'relative px-4 py-2 rounded-lg text-[14px] font-medium transition-colors duration-200 ease-titanium inline-flex items-center gap-2 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-1 focus-visible:ring-offset-[#07080A] disabled:opacity-45 disabled:cursor-not-allowed',
              isActive ? 'text-ink' : 'text-muted hover:text-ink'
            )}
          >
            {isActive && (
              <motion.span
                layoutId={`tabs-active-${layoutGroupId}`}
                transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                className="absolute inset-0 rounded-lg bg-white/[0.11] border border-hairline-strong shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]"
              />
            )}
            <span className="relative z-10 inline-flex items-center gap-2">
              <span>{item.label}</span>
              {item.badge !== undefined && (
                <span className="font-mono text-[13px] text-muted">{item.badge}</span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
};
