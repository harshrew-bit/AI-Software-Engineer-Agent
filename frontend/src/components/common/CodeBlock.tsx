import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CodeBlockProps {
  code: string | object | null | undefined;
  language?: string;
  maxHeight?: string;
  title?: string;
}

export const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  language = 'text',
  maxHeight = 'max-h-72',
  title,
}) => {
  const [copied, setCopied] = useState<boolean>(false);

  const formattedCode =
    typeof code === 'object' && code !== null
      ? JSON.stringify(code, null, 2)
      : String(code || '');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(formattedCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy code:', err);
    }
  };

  if (!formattedCode) {
    return (
      <div className="text-[13px] text-muted italic p-3">No content available</div>
    );
  }

  const isDiff = language.toLowerCase() === 'diff';

  return (
    <div className="glass-surface-code overflow-hidden max-w-full">
      {title && (
        <div className="flex items-center justify-between gap-3 px-4 py-2.5 bg-white/[0.03] border-b border-hairline text-[13px] font-mono text-ink">
          <span className="truncate font-medium">{title}</span>
          <span className="text-[13px] px-2.5 py-0.5 rounded-full bg-white/[0.06] text-muted uppercase tracking-wider border border-hairline shrink-0">
            {language}
          </span>
        </div>
      )}
      <div className="relative group">
        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy code"
          className="absolute top-2.5 right-2.5 px-2.5 py-1.5 rounded-lg bg-[#181D25] border border-hairline-strong text-muted hover:text-ink hover:border-white/35 transition-colors duration-200 text-[13px] inline-flex items-center gap-1.5 z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          title="Copy code"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-success" />
              <span className="text-[13px] text-success font-mono">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              <span className="text-[13px] font-mono">Copy</span>
            </>
          )}
        </button>

        <pre
          className={`p-4 pt-12 sm:pt-4 font-mono text-[13px] text-ink overflow-x-auto overflow-y-auto ${maxHeight} leading-relaxed select-text whitespace-pre`}
        >
          {isDiff ? (
            <code>
              {formattedCode.split('\n').map((line, idx) => {
                let lineClass = 'text-ink';
                if (line.startsWith('+') && !line.startsWith('+++')) {
                  lineClass =
                    'text-success bg-success/10 -mx-4 px-4 block border-l-2 border-success';
                } else if (line.startsWith('-') && !line.startsWith('---')) {
                  lineClass =
                    'text-error bg-error/10 -mx-4 px-4 block border-l-2 border-error';
                } else if (line.startsWith('@@')) {
                  lineClass =
                    'text-accent bg-accent/10 -mx-4 px-4 block font-semibold';
                }
                return (
                  <span key={idx} className={lineClass}>
                    {line}
                    {'\n'}
                  </span>
                );
              })}
            </code>
          ) : (
            <code>{formattedCode}</code>
          )}
        </pre>
      </div>
    </div>
  );
};
