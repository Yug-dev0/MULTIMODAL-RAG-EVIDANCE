import { useState, useEffect } from "react";

export function PDFViewer({ src, pageNumber }: { src: string; pageNumber?: number }) {
  const [currentPage, setCurrentPage] = useState<number | undefined>(pageNumber);
  const [pageInput, setPageInput] = useState<string>(pageNumber !== undefined ? String(pageNumber) : "1");
  const [zoom, setZoom] = useState<number>(100);

  useEffect(() => {
    setCurrentPage(pageNumber);
    if (pageNumber !== undefined) {
      setPageInput(String(pageNumber));
    }
  }, [pageNumber]);

  const handlePageSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const p = parseInt(pageInput, 10);
    if (!isNaN(p) && p > 0) {
      setCurrentPage(p);
    }
  };

  const handlePrevPage = () => {
    const next = Math.max(1, (currentPage ?? 1) - 1);
    setCurrentPage(next);
    setPageInput(String(next));
  };

  const handleNextPage = () => {
    const next = (currentPage ?? 1) + 1;
    setCurrentPage(next);
    setPageInput(String(next));
  };

  const hashParts: string[] = [];
  if (currentPage !== undefined) {
    hashParts.push(`page=${currentPage}`);
  }
  if (zoom !== 100) {
    hashParts.push(`zoom=${zoom}`);
  }
  const hash = hashParts.length > 0 ? `#${hashParts.join("&")}` : "";

  return (
    <div className="bracket-frame border border-hairline bg-panel p-2 flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline/60 pb-2 px-1">
        <form onSubmit={handlePageSubmit} className="flex items-center gap-1.5">
          <span className="font-mono text-[11px] text-dim">Page</span>
          <button
            type="button"
            onClick={handlePrevPage}
            disabled={currentPage !== undefined && currentPage <= 1}
            className="rounded bg-panel2 px-2 py-0.5 font-mono text-[11px] text-dim hover:text-ink disabled:opacity-40"
          >
            ◀
          </button>
          <input
            type="text"
            value={pageInput}
            onChange={(e) => setPageInput(e.target.value)}
            className="w-12 rounded border border-hairline bg-panel px-1.5 py-0.5 text-center font-mono text-xs text-ink focus:outline-none focus:border-signal"
          />
          <button
            type="button"
            onClick={handleNextPage}
            className="rounded bg-panel2 px-2 py-0.5 font-mono text-[11px] text-dim hover:text-ink"
          >
            ▶
          </button>
          <button
            type="submit"
            className="rounded bg-signal/15 px-2 py-0.5 font-mono text-[10px] text-signal hover:bg-signal/25"
          >
            Go
          </button>
        </form>

        <div className="flex items-center gap-1.5">
          <span className="font-mono text-[11px] text-dim">Zoom</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(50, z - 25))}
            className="rounded bg-panel2 px-2 py-0.5 font-mono text-[11px] text-dim hover:text-ink"
            title="Zoom out"
          >
            −
          </button>
          <span className="min-w-[42px] text-center font-mono text-[11px] text-ink">{zoom}%</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(200, z + 25))}
            className="rounded bg-panel2 px-2 py-0.5 font-mono text-[11px] text-dim hover:text-ink"
            title="Zoom in"
          >
            +
          </button>
          <button
            type="button"
            onClick={() => setZoom(100)}
            className="rounded bg-panel2 px-1.5 py-0.5 font-mono text-[10px] text-dim hover:text-ink"
            title="Reset zoom"
          >
            Reset
          </button>
        </div>
      </div>
      <iframe src={`${src}${hash}`} title="PDF preview" className="h-[600px] w-full rounded" data-testid="pdf-viewer" />
    </div>
  );
}
