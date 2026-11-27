import { useEffect, useState, useMemo } from "react";
import { apiClient, TopEntity } from "../../api/client";

export function EntitiesPage() {
  const [entities, setEntities] = useState<TopEntity[] | null>(null);
  const [search, setSearch] = useState("");
  const [selectedType, setSelectedType] = useState<string>("all");

  useEffect(() => {
    apiClient.getTopEntities(100).then(setEntities).catch(() => setEntities([]));
  }, []);

  const types = useMemo(() => {
    if (!entities) return [];
    const set = new Set<string>();
    entities.forEach((e) => {
      if (e.entity_type) set.add(e.entity_type);
    });
    return Array.from(set).sort();
  }, [entities]);

  const filtered = useMemo(() => {
    if (!entities) return [];
    return entities.filter((e) => {
      const matchSearch = e.canonical_name.toLowerCase().includes(search.toLowerCase());
      const matchType = selectedType === "all" || e.entity_type.toLowerCase() === selectedType.toLowerCase();
      return matchSearch && matchType;
    });
  }, [entities, search, selectedType]);

  return (
    <div>
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-4">
        <div>
          <p className="eyebrow mb-1">Explore</p>
          <h2 className="font-sans text-xl font-semibold text-ink">Entities</h2>
        </div>
        {entities && entities.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              placeholder="Search entities..."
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

      {entities === null ? (
        <p className="font-mono text-xs text-dim">Loading entities…</p>
      ) : entities.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-lg border border-hairline bg-panel p-10 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-signal/15 text-signal mb-3">
            <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.6">
              <path strokeLinecap="round" strokeLinejoin="round" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
            </svg>
          </div>
          <h3 className="font-sans text-base font-medium text-ink">No entities resolved yet</h3>
          <p className="mt-1 max-w-md font-sans text-xs text-dim leading-relaxed">
            Entities represent people, organizations, concepts, and locations discovered across your ingested documents, videos, and images.
          </p>
          <div className="mt-4 rounded border border-hairline/80 bg-panel2/50 px-4 py-3 text-left">
            <p className="font-mono text-[11px] text-signal font-semibold mb-1">To populate the knowledge graph:</p>
            <ol className="list-decimal list-inside space-y-1 font-sans text-xs text-dim">
              <li>Navigate to the <span className="text-ink font-medium">Upload</span> page</li>
              <li>Upload a document (PDF), recorded meeting (Video), or audio lecture</li>
              <li>The extraction pipeline will automatically resolve cross-modal entities</li>
            </ol>
          </div>
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded border border-hairline bg-panel p-8 text-center">
          <p className="font-sans text-xs text-dim">No entities matched your search query "{search}".</p>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-2 md:grid-cols-3 lg:grid-cols-4">
          {filtered.map((e) => (
            <div key={e.id} className="border border-hairline bg-panel p-3 transition-colors hover:border-signal/30">
              <p className="truncate font-sans text-sm text-ink" title={e.canonical_name}>{e.canonical_name}</p>
              <p className="font-mono text-[10px] uppercase tracking-wide text-dim">{e.entity_type}</p>
              <p className="mt-1 font-mono text-[11px] text-signal">{e.mention_count} mention{e.mention_count === 1 ? "" : "s"}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
