import React, { useState } from 'react';
import { Check, Copy, Loader2 } from 'lucide-react';
import { CodeBlock } from '../common/CodeBlock';
import { Badge, GlassPanel } from '../ui';

interface ModifiedFilesViewProps {
  modifiedFiles: string[];
  diff: string | null;
  diffLoading?: boolean;
}

export const ModifiedFilesView: React.FC<ModifiedFilesViewProps> = ({
  modifiedFiles,
  diff,
  diffLoading = false,
}) => {
  const [activeTab, setActiveTab] = useState<'files' | 'diff'>('diff');
  const [copiedFile, setCopiedFile] = useState<string | null>(null);

  const hasFiles = modifiedFiles && modifiedFiles.length > 0;
  const hasDiff = !!diff && diff.trim().length > 0;

  const handleCopyPath = async (filePath: string) => {
    try {
      await navigator.clipboard.writeText(filePath);
      setCopiedFile(filePath);
      setTimeout(() => setCopiedFile(null), 2000);
    } catch (err) {
      console.error('Failed to copy file path:', err);
    }
  };

  if (!hasFiles && !hasDiff) {
    return (
      <GlassPanel className="p-8 text-center space-y-1.5">
        <h4 className="text-[15px] font-semibold text-ink">No modified files yet</h4>
        <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
          Files edited or created during the run will appear here with unified git diffs.
        </p>
      </GlassPanel>
    );
  }

  return (
    <GlassPanel className="p-5 sm:p-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-5 pb-4 border-b border-hairline">
        <div className="flex items-center gap-2.5 flex-wrap">
          <h3 className="text-[15px] font-semibold text-ink tracking-tight">
            Changes
          </h3>
          <Badge variant="neutral" size="sm" mono>
            {modifiedFiles.length} {modifiedFiles.length === 1 ? 'file' : 'files'}
          </Badge>
        </div>

        <div className="inline-flex items-center gap-1 bg-surface-code p-1 rounded-xl border border-hairline text-[13px] font-mono self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setActiveTab('diff')}
            className={`px-3 py-1.5 rounded-lg font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
              activeTab === 'diff'
                ? 'bg-white/[0.12] text-ink border border-hairline-strong'
                : 'text-muted hover:text-ink border border-transparent'
            }`}
          >
            Unified Diff
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('files')}
            className={`px-3 py-1.5 rounded-lg font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
              activeTab === 'files'
                ? 'bg-white/[0.12] text-ink border border-hairline-strong'
                : 'text-muted hover:text-ink border border-transparent'
            }`}
          >
            Files ({modifiedFiles.length})
          </button>
        </div>
      </div>

      {activeTab === 'diff' ? (
        <div>
          {diffLoading ? (
            <div className="p-10 text-center text-muted text-[14px] flex items-center justify-center gap-2 font-mono">
              <Loader2 className="w-4 h-4 animate-spin text-accent" />
              <span>Loading unified git diff...</span>
            </div>
          ) : hasDiff ? (
            <CodeBlock
              code={diff}
              language="diff"
              maxHeight="max-h-[32rem]"
              title="git diff"
            />
          ) : (
            <div className="p-8 text-center text-muted text-[14px] font-mono">
              No active diff staged in the workspace.
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-2">
          {modifiedFiles.map((file, idx) => (
            <div
              key={idx}
              className="glass-surface-code p-3.5 flex items-center justify-between gap-3 font-mono text-[13px] text-ink"
            >
              <span className="truncate min-w-0">{file}</span>

              <button
                type="button"
                onClick={() => handleCopyPath(file)}
                className="p-1.5 rounded text-muted hover:text-ink transition-colors shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                title="Copy file path"
                aria-label={`Copy path ${file}`}
              >
                {copiedFile === file ? (
                  <Check className="w-4 h-4 text-success" />
                ) : (
                  <Copy className="w-4 h-4" />
                )}
              </button>
            </div>
          ))}
        </div>
      )}
    </GlassPanel>
  );
};

export default ModifiedFilesView;
