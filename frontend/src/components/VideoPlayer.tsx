import { useEffect, useRef, useState } from "react";

const SPEED_OPTIONS = [0.5, 0.75, 1, 1.25, 1.5, 2];

export function VideoPlayer({ src, seekToSeconds }: { src: string; seekToSeconds?: number }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || seekToSeconds === undefined) return;
    // Setting currentTime before the browser has loaded the video's
    // metadata (readyState 0, the common case right after src changes) is
    // silently dropped -- it must be applied once loadedmetadata fires, not
    // synchronously on mount.
    const applySeek = () => {
      video.currentTime = seekToSeconds;
    };
    if (video.readyState >= 1) {
      applySeek();
      return;
    }
    video.addEventListener("loadedmetadata", applySeek);
    return () => video.removeEventListener("loadedmetadata", applySeek);
  }, [seekToSeconds, src]);

  const handleSpeedChange = (speed: number) => {
    setPlaybackSpeed(speed);
    if (videoRef.current) {
      videoRef.current.playbackRate = speed;
    }
  };

  const handleSkip = (seconds: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, videoRef.current.currentTime + seconds);
    }
  };

  return (
    <div className="bracket-frame border border-hairline bg-panel p-2 flex flex-col gap-2">
      <video ref={videoRef} src={src} controls className="w-full rounded" data-testid="video-player" />
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline/60 pt-2 px-1">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => handleSkip(-5)}
            title="Rewind 5 seconds"
            className="flex items-center gap-1 rounded bg-panel2 px-2 py-1 font-mono text-[11px] text-dim hover:text-ink hover:bg-signal/15 transition-colors"
          >
            ↺ -5s
          </button>
          <button
            type="button"
            onClick={() => handleSkip(5)}
            title="Fast forward 5 seconds"
            className="flex items-center gap-1 rounded bg-panel2 px-2 py-1 font-mono text-[11px] text-dim hover:text-ink hover:bg-signal/15 transition-colors"
          >
            +5s ↻
          </button>
        </div>
        <div className="flex items-center gap-1">
          <span className="font-mono text-[10px] text-dim uppercase">Speed:</span>
          {SPEED_OPTIONS.map((speed) => (
            <button
              key={speed}
              type="button"
              onClick={() => handleSpeedChange(speed)}
              className={`rounded px-1.5 py-0.5 font-mono text-[10px] transition-colors ${
                playbackSpeed === speed
                  ? "bg-signal text-void font-bold"
                  : "bg-panel2 text-dim hover:text-ink"
              }`}
            >
              {speed}x
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
