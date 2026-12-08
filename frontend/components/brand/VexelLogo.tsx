type VexelLogoProps = {
  size?: number;
  className?: string;
};

/**
 * Vexel "V" mark: a split chevron-V whose right arm is cut, with the pruned
 * chip lifted off. Pure filled polygons so edges stay crisp at 20–24px.
 */
export function VexelLogo({ size = 22, className = "" }: VexelLogoProps) {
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
      {/* left arm */}
      <path d="M4 6h5.5L16 20v6L4 6Z" fill="#FBBF24" />
      {/* right arm, below the cut */}
      <path d="M23.8 13h-4.55L16 20v6l7.8-13Z" fill="#F59E0B" />
      {/* pruned chip, lifted off the right arm */}
      <path d="M29.2 4.8h-5.5l-2.09 4.5h4.89l2.7-4.5Z" fill="#F59E0B" opacity="0.45" />
    </svg>
  );
}
