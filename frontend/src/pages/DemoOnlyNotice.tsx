import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { buttonClasses, GlassPanel } from '../components/ui';

export const DemoOnlyNotice: React.FC = () => {
  return (
    <div className="py-12 sm:py-16 max-w-xl mx-auto">
      <GlassPanel className="p-6 sm:p-8 space-y-5">
        <div className="space-y-2">
          <h1 className="text-xl font-semibold tracking-tight text-ink">
            Live runs execute locally
          </h1>
          <p className="text-[15px] text-muted leading-relaxed">
            This hosted preview is running in demo-only mode without a live Docker sandbox backend. Inspect a recorded run on the demo route or run the backend locally for live workflows.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <Link to="/demo" className={buttonClasses({ variant: 'primary', size: 'md' })}>
            <span>View demo run</span>
            <ArrowRight className="w-4 h-4" />
          </Link>
          <Link to="/" className={buttonClasses({ variant: 'ghost', size: 'md' })}>
            Back to home
          </Link>
        </div>
      </GlassPanel>
    </div>
  );
};
