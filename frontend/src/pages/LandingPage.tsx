import React, { useRef } from 'react';
import { Link } from 'react-router-dom';
import { motion, useScroll } from 'framer-motion';
import { ArrowRight, ExternalLink } from 'lucide-react';
import { buttonClasses, GlassPanel } from '../components/ui';
import { IS_DEMO_ONLY } from '../api/client';

interface WorkflowStep {
  index: string;
  name: string;
  detail: string;
}

const WORKFLOW_STEPS: WorkflowStep[] = [
  {
    index: '01',
    name: 'Analyse',
    detail:
      'Scans repository structure, dependencies, and test configuration, indexing snapshots into SQLite when knowledge retrieval is enabled.',
  },
  {
    index: '02',
    name: 'Plan',
    detail:
      'Generates a structured implementation plan with ordered steps and target file paths before editing.',
  },
  {
    index: '03',
    name: 'Code',
    detail:
      'Runs bounded multi-round tool calls through ToolRegistry with phase-enforced category permissions.',
  },
  {
    index: '04',
    name: 'Test',
    detail:
      'Executes repository test runners inside an isolated sandbox and parses pass, failure, and error counts.',
  },
  {
    index: '05',
    name: 'Debug',
    detail:
      'Diagnoses failing stdout and stderr traces and feeds targeted guidance back into the coding loop.',
  },
  {
    index: '06',
    name: 'Review',
    detail:
      'Audits the unified git diff against the base branch and commits verified changes locally.',
  },
  {
    index: '07',
    name: 'Pull request',
    detail:
      'Pauses for human approval bound to the repository, branch, and commit SHA before pushing and opening a GitHub PR.',
  },
];

const THREE_POINTS = [
  {
    title: 'Sandboxed execution',
    description:
      'Commands and test suites run inside ephemeral Docker containers with all Linux capabilities dropped, no-new-privileges, PID limits, and read-only .git mounts, failing closed outside development.',
  },
  {
    title: 'Human approval before risky actions',
    description:
      'Destructive file edits, custom shell commands, GitHub mutations, and live branch pushes pause for task-scoped, single-use approvals verified against a SHA-256 payload hash.',
  },
  {
    title: 'Self-healing test loop',
    description:
      'Failed sandbox test runs route back through debugging diagnostics and coding retries up to the configured max_retries limit before committing or failing.',
  },
];

export const LandingPage: React.FC = () => {
  const pathRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: pathRef,
    offset: ['start 0.8', 'end 0.55'],
  });

  return (
    <div className="space-y-20 md:space-y-28 pb-8">
      {/* 1. Hero */}
      <section className="pt-8 md:pt-16 max-w-3xl">
        <GlassPanel className="p-6 sm:p-8 md:p-12">
          <h1 className="text-3xl sm:text-5xl md:text-6xl font-semibold tracking-tight text-ink leading-[1.08]">
            From instruction to pull request.
          </h1>
          <p className="mt-5 text-[15px] sm:text-base text-muted leading-relaxed max-w-xl">
            Point an autonomous LangGraph agent at a repository and an engineering task; it plans the changes, verifies tests inside a sandbox, and waits for your sign-off before pushing code.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            {IS_DEMO_ONLY ? (
              <>
                <Link to="/demo" className={buttonClasses({ variant: 'primary', size: 'lg' })}>
                  <span>View demo run</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
                <Link to="/app" className={buttonClasses({ variant: 'secondary', size: 'lg' })}>
                  Open workspace
                </Link>
              </>
            ) : (
              <>
                <Link to="/app" className={buttonClasses({ variant: 'primary', size: 'lg' })}>
                  <span>Open workspace</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
                <Link to="/demo" className={buttonClasses({ variant: 'secondary', size: 'lg' })}>
                  View demo run
                </Link>
              </>
            )}
          </div>
        </GlassPanel>
      </section>

      {/* 2. How it works */}
      <section className="space-y-8">
        <GlassPanel className="max-w-xl p-6 space-y-2">
          <h2 className="text-2xl md:text-3xl font-semibold tracking-tight text-ink">
            How it works
          </h2>
          <p className="text-[15px] text-muted leading-relaxed">
            Every task progresses through seven deterministic graph stages, persisting resumable state whenever execution pauses.
          </p>
        </GlassPanel>

        <div ref={pathRef} className="relative pl-7 md:pl-10">
          <div
            aria-hidden="true"
            className="absolute left-2.5 md:left-4 top-2 bottom-2 w-px bg-hairline"
          />
          <motion.div
            aria-hidden="true"
            style={{ scaleY: scrollYProgress }}
            className="origin-top absolute left-2.5 md:left-4 top-2 bottom-2 w-px bg-accent"
          />

          <div className="space-y-4">
            {WORKFLOW_STEPS.map((step) => (
              <motion.div
                key={step.index}
                initial={{ opacity: 0, y: 12 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.35 }}
                transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                className="relative"
              >
                <span
                  aria-hidden="true"
                  className="absolute -left-[22px] md:-left-[29px] top-6 w-2.5 h-2.5 rounded-full bg-[#07080A] border border-accent"
                />
                <GlassPanel className="p-5 md:p-6">
                  <div className="flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-4">
                    <span className="font-mono text-[13px] text-accent shrink-0">
                      {step.index}
                    </span>
                    <div className="space-y-1">
                      <h3 className="text-base font-semibold tracking-tight text-ink">
                        {step.name}
                      </h3>
                      <p className="text-[15px] text-muted leading-relaxed">
                        {step.detail}
                      </p>
                    </div>
                  </div>
                </GlassPanel>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* 3. Three short points */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4 md:gap-6">
        {THREE_POINTS.map((point) => (
          <GlassPanel key={point.title} className="p-6 flex flex-col gap-2.5">
            <h3 className="text-base font-semibold tracking-tight text-ink">
              {point.title}
            </h3>
            <p className="text-[15px] text-muted leading-relaxed">
              {point.description}
            </p>
          </GlassPanel>
        ))}
      </section>

      {/* 4. Minimal footer */}
      <footer className="pt-8 border-t border-hairline flex flex-wrap items-center justify-between gap-3 text-[13px] text-muted">
        <span>AI Software Engineer Agent</span>
        <a
          href="https://github.com/harshrew-bit/AI-Software-Engineer-Agent"
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 text-muted hover:text-ink transition-colors duration-200 rounded px-1 py-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <span>GitHub</span>
          <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </footer>
    </div>
  );
};
