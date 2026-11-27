import { useEffect, useState, useMemo } from "react";
import { apiClient, EventRow } from "../../api/client";

export function EventsPage({ onOpen }: { onOpen: (id: string) => void }) {
  const [events, setEvents] = useState<EventRow[] | null>(null);
  const [search, setSearch] = useState("");
  const [selectedType, setSelectedType] = useState<string>("all");

  useEffect(() => {
    apiClient.getEvents(100).then(setEvents).catch(() => setEvents([]));
  }, []);

  const types = useMemo(() => {
    if (!events) return [];
    const set = new Set<string>();
    events.forEach((ev) => {
      if (ev.event_type) set.add(ev.event_type);
    });
    return Array.from(set).sort();
  }, [events]);

  const filtered = useMemo(() => {
    if (!events) return [];
    return events.filter((ev) => {
      const matchSearch =
        (ev.title?.toLowerCase().includes(search.toLowerCase()) ?? false) ||
        (ev.summary?.toLowerCase().includes(search.toLowerCase()) ?? false);
      const matchType = selectedType === "all" || ev.event_type.toLowerCase() === selectedType.toLowerCase();
      return matchSearch && matchType;
    });
  }, [events, search, selectedType]);

  return (
    <div>
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-4">
        <div>
          <p className="eyebrow mb-1">Explore</p>
          <h2 className="font-sans text-2xl font-semibold text-ink">Knowledge events</h2>
        </div>
        {events && events.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              placeholder="Search events..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="rounded border border-hairline bg-panel px-3 py-1.5 font-sans text-xs text-ink placeholder:text-dim focus:outline-none focus:border-signal"
            />
            {types.length > 1 && (
              <select
                value={selectedType}
                onChange={(e) => setSelectedType(e.target.value)}
                className="rounded border border-hairline bg-panel px-2.5 py-1.5 font-mono text-xs text-ink focus:outline-none focus:border-signal"
              >
                <option value="all">All Types</option>
                {types.map((t) => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      {events === null ? (
        <p className="font-mono text-xs text-dim">Loading events…</p>
      ) : events.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-lg border border-hairline bg-panel p-10 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-signal/15 text-signal mb-3">
            <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.6">
              <path strokeLinecap="round" strokeLinejoin="round" d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" />
            </svg>
          </div>
          <h3 className="font-sans text-base font-medium text-ink">No knowledge events assembled yet</h3>
          <p className="mt-1 max-w-md font-sans text-xs text-dim leading-relaxed">
            Events represent cross-modal temporal and semantic milestones linked across text transcripts, video scenes, and document sections.
          </p>
          <div className="mt-4 rounded border border-hairline/80 bg-panel2/50 px-4 py-3 text-left">
            <p className="font-mono text-[11px] text-signal font-semibold mb-1">To construct timeline events:</p>
            <ol className="list-decimal list-inside space-y-1 font-sans text-xs text-dim">
              <li>Upload time-indexed sources like video recordings, podcast audio, or slide decks</li>
              <li>Semantic segmentation groups co-occurring evidence units into discrete events</li>
              <li>Use the <span className="text-ink font-medium">Timeline</span> view to navigate temporal progression</li>
            </ol>
          </div>
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded border border-hairline bg-panel p-8 text-center">
          <p className="font-sans text-xs text-dim">No events matched your search query "{search}".</p>
        </div>
      ) : (
        <div className="flex flex-col gap-2">
          {filtered.map((ev) => (
            <button
              key={ev.id}
              onClick={() => onOpen(ev.id)}
              className="card flex flex-col items-start gap-1 p-4 text-left transition-colors hover:border-signal/40"
            >
              <div className="flex w-full items-center justify-between">
                <span className="rounded bg-signal/15 px-2 py-0.5 font-mono text-[10px] uppercase text-signal">{ev.event_type}</span>
                <span className="font-mono text-[10px] text-dim">{Math.round(ev.confidence * 100)}% confidence</span>
              </div>
              <p className="mt-2 font-sans text-sm text-ink">{ev.title}</p>
              <p className="mt-1 text-[12px] text-dim">{ev.summary}</p>
              <div className="mt-1 flex items-center gap-3 font-mono text-[10px] text-dim">
                {ev.timestamp_start !== null && <span>t {ev.timestamp_start.toFixed(1)}–{ev.timestamp_end?.toFixed(1)}s</span>}
                <span>{ev.evidence_count ?? 0} evidence</span>
                <span>{ev.relationship_count ?? 0} relationships</span>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
