"use client";

import { useCallback, useRef, useState } from "react";
import { createSession, fetchSessionLogs, sendChat } from "@/lib/api/client";
import type {
  ChatCompletionResponse,
  ContextItemInput,
  VexelDecision,
  PromptSavingsTelemetry,
} from "@/lib/api/types";
import { normalizePromptSavings } from "@/lib/formatSavings";
import type { ProviderId } from "@/lib/providerDetect";
import { formatAssistantMessage, formatRequestError } from "./formatAssistant";
import type { ChatMessage } from "@/components/chat/MessageBubble";

const MAX_ITEMS = 80;
const MAX_ITEM_CHARS = 12000;

export type SendOptions = {
  provider?: ProviderId;
  main_model?: string;
  api_key?: string;
  /** Only with provider "custom": the https:// OpenAI-compatible endpoint. */
  base_url?: string;
  comparison_enabled: boolean;
};

export function useVexelChat({
  sessionLabel,
  systemItems = [],
}: {
  sessionLabel: string;
  systemItems?: ContextItemInput[];
}) {
  const [session, setSession] = useState<{ id: string; token: string } | null>(
    null,
  );
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const [savings, setSavings] = useState<PromptSavingsTelemetry | null>(null);
  const [decisions, setDecisions] = useState<VexelDecision[]>([]);
  const [itemsById, setItemsById] = useState<Record<string, ContextItemInput>>(
    {},
  );
  const [lastModel, setLastModel] = useState<string | null>(null);
  const [lastUsage, setLastUsage] = useState<ChatCompletionResponse["usage"]>(null);
  const [lastComparison, setLastComparison] = useState<boolean | null>(null);
  const [logsError, setLogsError] = useState<string | null>(null);
  const history = useRef<ContextItemInput[]>([]);
  const turn = useRef(0);

  const send = useCallback(
    async (
      text: string,
      options: SendOptions,
      extraItems: ContextItemInput[] = [],
    ) => {
      const content = text.trim();
      if (!content || busy) return;
      turn.current += 1;
      const n = turn.current;
      const userItem: ContextItemInput = {
        id: `u-${n}`,
        role: "user",
        content: content.slice(0, MAX_ITEM_CHARS),
        step: n,
      };
      setMessages((m) => [...m, { id: userItem.id, role: "user", content }]);
      setBusy(true);

      const fresh = [userItem, ...extraItems];
      const room = MAX_ITEMS - systemItems.length - fresh.length;
      const items = [
        ...systemItems,
        ...history.current.slice(-Math.max(room, 0)),
        ...fresh,
      ];

      try {
        let sid = session;
        if (!sid) {
          const created = await createSession(sessionLabel);
          sid = { id: created.id, token: created.session_token };
          setSession(sid);
        }
        const res = await sendChat({
          session_id: sid.id,
          session_token: sid.token,
          items,
          ...options,
        });
        const display = formatAssistantMessage(res);
        history.current = [...history.current, ...fresh];
        if (display.kind === "text") {
          history.current.push({
            id: `a-${n}`,
            role: "assistant",
            content: display.content.slice(0, MAX_ITEM_CHARS),
            step: n,
          });
        }
        setItemsById(Object.fromEntries(items.map((item) => [item.id, item])));
        setLastModel(res.main_model ?? null);
        setLastUsage(res.usage ?? null);
        setLastComparison(res.comparison_enabled);
        setSavings(normalizePromptSavings(res.prompt_savings));
        setDecisions(res.optimization.decisions);
        setMessages((m) => [...m, { id: `a-${n}`, role: "assistant", display }]);
      } catch (error) {
        setMessages((m) => [
          ...m,
          { id: `a-${n}`, role: "assistant", display: formatRequestError(error) },
        ]);
      } finally {
        setBusy(false);
      }
    },
    [busy, session, sessionLabel, systemItems],
  );

  const reset = useCallback(() => {
    history.current = [];
    turn.current = 0;
    setSession(null);
    setMessages([]);
    setSavings(null);
    setDecisions([]);
    setItemsById({});
    setLastModel(null);
    setLastComparison(null);
    setLastUsage(null);
    setLogsError(null);
  }, []);

  const downloadLogs = useCallback(async () => {
    if (!session) return;
    setLogsError(null);
    try {
      const logs = await fetchSessionLogs(session.id, session.token);
      const blob = new Blob([JSON.stringify(logs, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `vexel-${session.id}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      setLogsError(
        `Could not download logs: ${error instanceof Error ? error.message : "request failed"}`,
      );
    }
  }, [session]);

  return {
    session,
    messages,
    busy,
    savings,
    decisions,
    itemsById,
    lastModel,
    lastComparison,
    lastUsage,
    logsError,
    hasRun: savings !== null,
    send,
    reset,
    downloadLogs,
  };
}
