import React from 'react';
import { cn } from './utils';

export interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  rounded?: 'sm' | 'md' | 'lg' | 'full';
}

const radiusMap: Record<NonNullable<SkeletonProps['rounded']>, string> = {
  sm: 'rounded',
  md: 'rounded-lg',
  lg: 'rounded-2xl',
  full: 'rounded-full',
};

export const Skeleton: React.FC<SkeletonProps> = ({
  rounded = 'md',
  className,
  ...props
}) => {
  return (
    <div
      aria-hidden="true"
      className={cn(
        'bg-white/[0.06] border border-white/[0.04] animate-pulse',
        radiusMap[rounded],
        className
      )}
      {...props}
    />
  );
};
