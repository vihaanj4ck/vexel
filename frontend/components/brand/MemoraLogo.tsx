type MemoraLogoProps = {
  size?: number;
  className?: string;
};

/** Geometric M + context nodes + flow (inline SVG). */
export function MemoraLogo({ size = 24, className = "" }: MemoraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden
    >
      <path
        d="M5 23V9l4.5 7 4.5-7v14"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="21.5" cy="9.5" r="1.75" fill="#34d399" />
      <circle cx="25.5" cy="15" r="1.25" fill="#22d3ee" />
      <circle cx="19.5" cy="19.5" r="1.25" fill="#94a3b8" opacity="0.85" />
      <path
        d="M21.5 9.5c1.8 1.6 2.8 3.4 2.8 5.5s-1 3.9-2.8 5.5"
        stroke="#34d399"
        strokeWidth="1"
        strokeLinecap="round"
        opacity="0.9"
      />
      <path
        d="M19.5 19.5h7"
        stroke="#22d3ee"
        strokeWidth="1"
        strokeLinecap="round"
        opacity="0.75"
      />
    </svg>
  );
}
