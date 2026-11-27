interface SkeletonProps {
  className?: string;
}

export function Skeleton({ className = "" }: SkeletonProps) {
  return (
    <div
      className={`animate-pulse rounded bg-panel2/80 ${className}`}
      aria-hidden="true"
    />
  );
}
