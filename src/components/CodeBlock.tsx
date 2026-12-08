import { useEffect, useState } from 'react'
import { Check, Copy, FileCode2 } from 'lucide-react'
import { PrismLight as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark, oneLight } from 'react-syntax-highlighter/dist/esm/styles/prism'
import python from 'react-syntax-highlighter/dist/esm/languages/prism/python'
import bash from 'react-syntax-highlighter/dist/esm/languages/prism/bash'
import yaml from 'react-syntax-highlighter/dist/esm/languages/prism/yaml'
import json from 'react-syntax-highlighter/dist/esm/languages/prism/json'
import markup from 'react-syntax-highlighter/dist/esm/languages/prism/markup'
import { useTheme } from 'next-themes'
import type { CodeBlock as CodeBlockType } from '@/types/course'

SyntaxHighlighter.registerLanguage('python', python)
SyntaxHighlighter.registerLanguage('bash', bash)
SyntaxHighlighter.registerLanguage('yaml', yaml)
SyntaxHighlighter.registerLanguage('json', json)
SyntaxHighlighter.registerLanguage('csv', markup)

export function CodeBlock({ block }: { block: CodeBlockType }) {
  const [copied, setCopied] = useState(false)
  const { resolvedTheme } = useTheme()

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), 1800)
    return () => window.clearTimeout(timer)
  }, [copied])

  async function copyCode() {
    try {
      await navigator.clipboard.writeText(block.code)
      setCopied(true)
    } catch {
      const textarea = document.createElement('textarea')
      textarea.value = block.code
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      textarea.remove()
      setCopied(true)
    }
  }

  return (
    <div className="my-6 overflow-hidden rounded-xl border border-code-border bg-code shadow-code">
      <div className="flex min-h-12 items-center justify-between gap-3 border-b border-code-border px-4 py-2">
        <div className="flex min-w-0 items-center gap-2 text-xs font-medium text-code-muted">
          <FileCode2 className="size-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{block.title}</span>
          <span className="hidden rounded border border-code-border px-1.5 py-0.5 text-[10px] uppercase tracking-wider sm:inline">{block.language}</span>
        </div>
        <button
          type="button"
          onClick={copyCode}
          className="inline-flex min-h-9 shrink-0 cursor-pointer items-center gap-1.5 rounded-md px-2 text-xs text-code-muted transition hover:bg-code-hover hover:text-code focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          aria-label={copied ? 'Код скопирован' : 'Скопировать код'}
        >
          {copied ? <Check className="size-4 text-success" /> : <Copy className="size-4" />}
          <span>{copied ? 'Готово' : 'Копировать'}</span>
        </button>
      </div>
      <SyntaxHighlighter
        language={block.language === 'text' || block.language === 'gitignore' ? undefined : block.language}
        style={resolvedTheme === 'dark' ? oneDark : oneLight}
        customStyle={{
          margin: 0,
          padding: '1.25rem',
          background: 'transparent',
          fontSize: '0.8125rem',
          lineHeight: '1.7',
          maxWidth: '100%',
          overflowX: 'auto',
        }}
        codeTagProps={{ style: { fontFamily: 'var(--font-mono)' } }}
      >
        {block.code}
      </SyntaxHighlighter>
    </div>
  )
}
