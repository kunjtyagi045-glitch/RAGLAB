import { useEffect, useRef, useState } from 'react'
import { Send, Bot, User, BookOpen, Loader2, AlertCircle } from 'lucide-react'
import { streamQuery, type Citation } from '../api/query'
import { useAuthStore } from '../store/authStore'
import { clsx } from 'clsx'
import ReactMarkdown from 'react-markdown'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  streaming?: boolean
}

function CitationPanel({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null
  return (
    <div className="mt-3 space-y-2">
      <p className="flex items-center gap-1.5 text-xs font-medium text-gray-500">
        <BookOpen size={11} /> {citations.length} source{citations.length > 1 ? 's' : ''}
      </p>
      {citations.map((c) => (
        <div
          key={c.source_id}
          className="rounded-lg border border-gray-800 bg-surface-800 px-3 py-2 text-xs"
        >
          <div className="flex items-center justify-between">
            <span className="font-medium text-brand-400">[{c.source_id}] {c.filename}</span>
            {c.page_number != null && (
              <span className="text-gray-600">p.{c.page_number}</span>
            )}
          </div>
          <p className="mt-1 line-clamp-2 text-gray-500">{c.excerpt}</p>
        </div>
      ))}
    </div>
  )
}

function MessageBubble({ msg }: { msg: Message }) {
  const isUser = msg.role === 'user'
  return (
    <div className={clsx('flex gap-3', isUser && 'flex-row-reverse')}>
      {/* Avatar */}
      <div
        className={clsx(
          'flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full text-xs',
          isUser ? 'bg-brand-500 text-white' : 'bg-surface-800 text-gray-400',
        )}
      >
        {isUser ? <User size={13} /> : <Bot size={13} />}
      </div>

      {/* Bubble */}
      <div className={clsx('max-w-[75%]', isUser && 'items-end')}>
        <div
          className={clsx(
            'rounded-2xl px-4 py-2.5 text-sm leading-relaxed',
            isUser
              ? 'rounded-tr-sm bg-brand-500/20 text-gray-100'
              : 'rounded-tl-sm bg-surface-800 text-gray-100',
          )}
        >
          {isUser ? (
            msg.content
          ) : msg.content ? (
            <ReactMarkdown
              components={{
                h2: ({ children }) => <h2 className="mt-3 mb-1 text-sm font-bold text-gray-100">{children}</h2>,
                h3: ({ children }) => <h3 className="mt-2 mb-1 text-sm font-semibold text-gray-200">{children}</h3>,
                strong: ({ children }) => <strong className="font-semibold text-gray-100">{children}</strong>,
                ul: ({ children }) => <ul className="ml-4 mt-1 list-disc space-y-1 text-gray-200">{children}</ul>,
                ol: ({ children }) => <ol className="ml-4 mt-1 list-decimal space-y-1 text-gray-200">{children}</ol>,
                li: ({ children }) => <li className="text-sm">{children}</li>,
                p: ({ children }) => <p className="mb-1 text-sm text-gray-200">{children}</p>,
              }}
            >
              {msg.content}
            </ReactMarkdown>
          ) : (
            msg.streaming && <span className="animate-pulse text-gray-500">▌</span>
          )}
        </div>
        {!isUser && msg.citations && (
          <CitationPanel citations={msg.citations} />
        )}
      </div>
    </div>
  )
}

export default function ChatPage() {
  const { workspaceId } = useAuthStore()
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function sendMessage() {
    if (!input.trim() || streaming || !workspaceId) return

    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: 'user',
      content: input.trim(),
    }

    const assistantId = crypto.randomUUID()
    const assistantMsg: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      streaming: true,
    }

    setMessages((prev) => [...prev, userMsg, assistantMsg])
    setInput('')
    setStreaming(true)
    setError('')

    const history = messages.map((m) => ({ role: m.role, content: m.content }))

    try {
      let fullText = ''
      for await (const chunk of streamQuery(workspaceId, userMsg.content, history)) {
        if (chunk.type === 'delta') {
          fullText += chunk.text
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, content: fullText, streaming: true }
                : m,
            ),
          )
        } else if (chunk.type === 'done') {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, streaming: false, citations: chunk.citations }
                : m,
            ),
          )
        }
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Query failed'
      setError(msg)
      setMessages((prev) => prev.filter((m) => m.id !== assistantId))
    } finally {
      setStreaming(false)
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  if (!workspaceId) {
    return (
      <div className="flex flex-1 items-center justify-center text-sm text-gray-500">
        Select a workspace first.
      </div>
    )
  }

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      {/* Header */}
      <div className="flex items-center border-b border-gray-800 px-6 py-3.5">
        <h1 className="text-base font-semibold text-gray-100">Chat</h1>
        {streaming && (
          <span className="ml-3 flex items-center gap-1.5 text-xs text-gray-500">
            <Loader2 size={12} className="animate-spin" /> Generating…
          </span>
        )}
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-surface-800">
              <Bot size={22} className="text-brand-400" />
            </div>
            <div>
              <p className="font-medium text-gray-300">Ask anything about your documents</p>
              <p className="mt-1 text-sm text-gray-600">
                Your answer will be sourced and cited from indexed documents
              </p>
            </div>
          </div>
        ) : (
          <div className="space-y-6">
            {messages.map((msg) => (
              <MessageBubble key={msg.id} msg={msg} />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Error */}
      {error && (
        <div className="mx-6 mb-3 flex items-center gap-2 rounded-lg border border-red-800 bg-red-950/40 px-3 py-2 text-xs text-red-400">
          <AlertCircle size={13} /> {error}
        </div>
      )}

      {/* Input */}
      <div className="border-t border-gray-800 px-6 py-4">
        <div className="flex items-end gap-3 rounded-xl border border-gray-700 bg-surface-800 px-4 py-3 focus-within:border-brand-500 transition-colors">
          <textarea
            ref={textareaRef}
            className="flex-1 resize-none bg-transparent text-sm text-gray-100 placeholder-gray-600 focus:outline-none"
            placeholder="Ask a question… (Enter to send, Shift+Enter for newline)"
            rows={1}
            value={input}
            onChange={(e) => {
              setInput(e.target.value)
              e.target.style.height = 'auto'
              e.target.style.height = `${Math.min(e.target.scrollHeight, 120)}px`
            }}
            onKeyDown={handleKeyDown}
            disabled={streaming}
          />
          <button
            className={clsx(
              'flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg transition-colors',
              input.trim() && !streaming
                ? 'bg-brand-500 text-white hover:bg-brand-600'
                : 'bg-gray-700 text-gray-500 cursor-not-allowed',
            )}
            onClick={sendMessage}
            disabled={!input.trim() || streaming}
          >
            {streaming ? <Loader2 size={14} className="animate-spin" /> : <Send size={14} />}
          </button>
        </div>
      </div>
    </div>
  )
}
