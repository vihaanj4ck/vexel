"use client";

import { useState, type ReactNode } from "react";
import type { AssistantDisplay } from "@/lib/chat/formatAssistant";

export type ChatMessage =
  | { id: string; role: "user"; content: string }
  | { id: string; role: "assistant"; display: AssistantDisplay };

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={key} className="rounded bg-white/[0.07] px-1 py-0.5 font-mono text-[0.88em] text-ink">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={key} className="font-semibold text-ink">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="my-3 overflow-hidden rounded-lg border border-line bg-canvas">
      <div className="flex items-center justify-between border-b border-line px-3 py-1.5">
        <span className="font-mono text-[11px] text-muted">{lang || "code"}</span>
        <button
          type="button"
          onClick={() => {
            void navigator.clipboard?.writeText(code).then(() => {
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            });
          }}
          className="font-mono text-[11px] text-muted hover:text-primary"
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-[13px] leading-relaxed text-ink/90">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function RichText({ content }: { content: string }) {
  const segments = content.split(/```/);
  return (
    <>
      {segments.map((segment, i) => {
        if (i % 2 === 1) {
          const newline = segment.indexOf("\n");
          const lang = newline === -1 ? "" : segment.slice(0, newline).trim();
          const code = newline === -1 ? segment : segment.slice(newline + 1);
          return <CodeBlock key={i} lang={lang} code={code.replace(/\n$/, "")} />;
        }
        if (!segment.trim()) return null;
        return (
          <p key={i} className="whitespace-pre-wrap">
            {renderInline(segment.replace(/^\n+|\n+$/g, ""), String(i))}
          </p>
        );
      })}
    </>
  );
}

export function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[min(680px,88%)] rounded-2xl rounded-br-md bg-primary/12 px-4 py-2.5 text-[15px] leading-relaxed text-ink ring-1 ring-primary/25">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
      </div>
    );
  }

  const { display } = message;
  if (display.kind === "provider_failure") {
    return (
      <div className="flex justify-start">
        <div
          role="alert"
          className="max-w-[min(680px,92%)] rounded-xl border border-warn/35 bg-warn/[0.06] px-4 py-3"
        >
          <p className="font-mono text-[12px] font-semibold tracking-wide text-warn">
            {display.title.toUpperCase()}
          </p>
          <p className="mt-1.5 break-words text-[14px] leading-relaxed text-ink/85">
            {display.detail}
          </p>
          <p className="mt-2 font-mono text-[11px] text-muted">{display.status}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div className="w-full max-w-[min(720px,100%)] space-y-2 break-words text-[15px] leading-relaxed text-ink/90">
        <p className="font-mono text-[11px] text-primary/90">MEMORA</p>
        <RichText content={display.content} />
      </div>
    </div>
  );
}
