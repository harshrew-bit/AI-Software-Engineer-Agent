import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { cn } from '../ui/utils';

interface NavbarProps {
  onBackToDashboard?: () => void;
  showBack?: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  onBackToDashboard,
  showBack = false,
}) => {
  const { pathname } = useLocation();

  const navItems = [
    { to: '/app', label: 'Workspace' },
    { to: '/demo', label: 'Demo' },
  ];

  return (
    <header className="sticky top-0 z-40 w-full border-b border-hairline bg-[#090B0F]/[0.88] backdrop-blur-[24px]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          {showBack && onBackToDashboard && (
            <button
              type="button"
              onClick={onBackToDashboard}
              className="px-3 py-1.5 rounded-lg bg-white/[0.07] border border-hairline text-muted hover:text-ink hover:bg-white/[0.12] transition-colors duration-200 inline-flex items-center gap-1.5 text-[13px] font-medium shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              title="Return to Workspace"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Workspace</span>
            </button>
          )}

          <Link
            to="/"
            className="font-semibold text-[15px] tracking-tight text-ink hover:text-accent transition-colors duration-200 truncate rounded-md px-1 py-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            AI Software Engineer Agent
          </Link>
        </div>

        <nav aria-label="Primary navigation" className="flex items-center gap-1 shrink-0">
          {navItems.map((item) => {
            const isActive =
              pathname === item.to ||
              (item.to === '/app' && pathname.startsWith('/app/'));
            return (
              <Link
                key={item.to}
                to={item.to}
                className={cn(
                  'px-3 py-1.5 rounded-lg text-[14px] font-medium transition-colors duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent',
                  isActive
                    ? 'bg-white/[0.11] text-ink border border-hairline'
                    : 'text-muted hover:text-ink hover:bg-white/[0.06] border border-transparent'
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
