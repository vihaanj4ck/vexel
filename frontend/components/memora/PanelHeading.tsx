import type { ReactNode } from "react";

export function PanelHeading({ title, aside }: { title: string; aside?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <h3 className="font-mono text-[11px] font-semibold tracking-[0.16em] text-muted">{title}</h3>
      {aside}
    </div>
  );
}
