import React, { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { createTask } from '../../api/tasks';
import { Button, GlassPanel, Input, Textarea } from '../ui';
import type { CreateTaskRequest, TaskResponse } from '../../types/task';

interface CreateTaskFormProps {
  onTaskCreated: (task: TaskResponse) => void;
}

const EXAMPLE_PROMPTS = [
  {
    label: 'Hello World endpoint',
    instruction:
      'Add a /hello GET endpoint returning {"message": "Hello World"} and write unit tests covering the response.',
  },
  {
    label: 'Health check',
    instruction:
      'Implement a /health endpoint returning service status and uptime with unit test coverage.',
  },
  {
    label: 'Input validation',
    instruction:
      'Tighten Pydantic request schema validation for edge cases and add regression unit tests.',
  },
];

export const CreateTaskForm: React.FC<CreateTaskFormProps> = ({ onTaskCreated }) => {
  const [repositoryUrl, setRepositoryUrl] = useState<string>('');
  const [userInstruction, setUserInstruction] = useState<string>('');
  const [baseBranch, setBaseBranch] = useState<string>('main');
  const [workingBranch, setWorkingBranch] = useState<string>('');
  const [maxRetries, setMaxRetries] = useState<number>(5);

  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const submitForm = async () => {
    if (submitting) return;
    setError(null);

    const cleanRepo = repositoryUrl.trim();
    const cleanInstruction = userInstruction.trim();

    if (!cleanRepo) {
      setError('Repository URL is required.');
      return;
    }

    if (
      !cleanRepo.startsWith('http://') &&
      !cleanRepo.startsWith('https://')
    ) {
      setError('Provide a valid http(s) repository URL (for example https://github.com/owner/repo).');
      return;
    }

    if (cleanInstruction.length < 5) {
      setError('Instruction must be at least 5 characters.');
      return;
    }

    const parsedRetries = Number(maxRetries);
    const boundedRetries =
      Number.isFinite(parsedRetries) && parsedRetries >= 1 && parsedRetries <= 15
        ? Math.floor(parsedRetries)
        : 5;

    setSubmitting(true);
    try {
      const payload: CreateTaskRequest = {
        repository_url: cleanRepo,
        user_instruction: cleanInstruction,
        base_branch: baseBranch.trim() || 'main',
        working_branch: workingBranch.trim() || undefined,
        max_retries: boundedRetries,
      };
      const task = await createTask(payload);
      onTaskCreated(task);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Failed to start task.';
      setError(message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitForm();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLFormElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      void submitForm();
    }
  };

  return (
    <GlassPanel className="p-5 sm:p-6 md:p-8">
      <div className="space-y-1.5 pb-6 border-b border-hairline">
        <h1 className="text-2xl font-semibold tracking-tight text-ink">
          New task
        </h1>
        <p className="text-[15px] text-muted">
          Specify a repository and the change to implement.
        </p>
      </div>

      <form onSubmit={handleSubmit} onKeyDown={handleKeyDown} className="mt-6 space-y-5">
        {error && (
          <div
            role="alert"
            className="p-3.5 rounded-xl bg-error/10 border border-error/40 text-error text-[14px] leading-relaxed"
          >
            {error}
          </div>
        )}

        <Input
          label="Repository URL"
          mono
          value={repositoryUrl}
          onChange={(e) => setRepositoryUrl(e.target.value)}
          placeholder="https://github.com/owner/repository"
          disabled={submitting}
        />

        <div className="space-y-3">
          <Textarea
            label="Instruction"
            rows={5}
            maxLength={10000}
            showCount
            value={userInstruction}
            onChange={(e) => setUserInstruction(e.target.value)}
            placeholder="Describe what to implement, fix, or test..."
            disabled={submitting}
          />

          <div className="flex flex-wrap items-center gap-2">
            {EXAMPLE_PROMPTS.map((example) => (
              <button
                key={example.label}
                type="button"
                disabled={submitting}
                onClick={() => setUserInstruction(example.instruction)}
                className="px-3 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.11] border border-hairline hover:border-hairline-strong text-[13px] text-muted hover:text-ink transition-colors duration-200 disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                {example.label}
              </button>
            ))}
          </div>
        </div>

        <div className="pt-1">
          <button
            type="button"
            onClick={() => setShowAdvanced((prev) => !prev)}
            aria-expanded={showAdvanced}
            className="text-[13px] font-mono text-muted hover:text-ink inline-flex items-center gap-1.5 rounded-md py-1 px-1.5 -ml-1.5 transition-colors duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <span>Advanced settings</span>
            {showAdvanced ? (
              <ChevronUp className="w-4 h-4 text-accent" />
            ) : (
              <ChevronDown className="w-4 h-4" />
            )}
          </button>

          <AnimatePresence initial={false}>
            {showAdvanced && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                className="overflow-hidden"
              >
                <div className="mt-3 p-4 rounded-xl bg-surface-code border border-hairline grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <Input
                    label="Base branch"
                    mono
                    value={baseBranch}
                    onChange={(e) => setBaseBranch(e.target.value)}
                    placeholder="main"
                    disabled={submitting}
                  />
                  <Input
                    label="Working branch"
                    mono
                    value={workingBranch}
                    onChange={(e) => setWorkingBranch(e.target.value)}
                    placeholder="auto-generated"
                    disabled={submitting}
                  />
                  <Input
                    label="Max retries"
                    type="number"
                    mono
                    min={1}
                    max={15}
                    value={maxRetries}
                    onChange={(e) => setMaxRetries(Number(e.target.value))}
                    disabled={submitting}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <div className="pt-2 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <span className="text-[13px] font-mono text-muted">
            Press Cmd/Ctrl + Enter to submit
          </span>
          <Button type="submit" variant="primary" size="lg" loading={submitting}>
            {submitting ? 'Starting run' : 'Start run'}
          </Button>
        </div>
      </form>
    </GlassPanel>
  );
};
