import type { ReactNode } from "react";

type Props = {
  children: ReactNode;
  className?: string;
  /** HSL triplet, e.g. "150 70% 65%". */
  glowColor?: string;
  backgroundColor?: string;
  colors?: string[];
};

/** Subtle gradient border for the few panels that carry Vexel's key numbers. */
export function BorderGlow({
  children,
  className = "",
  glowColor = "38 92% 50%",
  backgroundColor = "#0c0e15",
  colors = ["#f59e0b80", "#22d3ee40", "#b4530980"],
}: Props) {
  return (
    <div
      className={`rounded-xl p-px ${className}`}
      style={{
        background: `conic-gradient(from 200deg at 50% 50%, ${colors.join(", ")}, ${colors[0]})`,
        boxShadow: `0 0 28px -8px hsl(${glowColor} / 0.25)`,
      }}
    >
      <div className="h-full rounded-[11px]" style={{ backgroundColor }}>
        {children}
      </div>
    </div>
  );
}
