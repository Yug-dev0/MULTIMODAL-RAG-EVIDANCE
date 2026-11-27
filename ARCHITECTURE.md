# Multimodal RAG Evidence Engine — System Architecture

This document provides a comprehensive technical overview of the **Multimodal Temporal Knowledge Graph RAG** engine. It details the pipeline stages, mathematical formulations for cross-modal linking and retrieval fusion, and underlying relational and graph data schemas.

---

## 1. High-Level Architecture Overview

```mermaid
flowchart TD
    subgraph Ingestion ["1. Multimodal Extraction"]
        RawVideo[Raw Video MP4/MOV] --> SceneDetect[PySceneDetect + FFmpeg Keyframes]
        RawAudio[Raw Audio WAV/MP3] --> WhisperASR[Faster-Whisper Timestamps]
        RawPDF[Spec / Document PDF] --> PyMuPDF[PyMuPDF Structural Extraction]
        RawImage[Diagram / Image PNG] --> OCR[Tesseract OCR + Bounding Boxes]
    end

    subgraph Normalization ["2. Evidence Units & Embeddings"]
        SceneDetect --> Units[Normalized Evidence Units]
        WhisperASR --> Units
        PyMuPDF --> Units
        OCR --> Units
        Units --> Embedder[CLIP / BGE Multimodal Embeddings]
    end

    subgraph Storage ["3. Dual-Tier Storage Layer"]
        Embedder --> PGVector[(PostgreSQL + pgvector)]
        Units --> PGVector
        Units --> Neo4jGraph[(Neo4j Graph Database)]
    end

    subgraph Linking ["4. Cross-Modal Linking & Resolution"]
        Units --> TemporalLink[Temporal Interval Alignment]
        Units --> EntityRes[Entity Resolution Cascade]
        Units --> RelInfer[Relationship & Contradiction Inference]
        TemporalLink --> Neo4jGraph
        EntityRes --> Neo4jGraph
        RelInfer --> Neo4jGraph
    end

    subgraph Retrieval ["5. Hybrid Query & Synthesis"]
        UserQuery[User Natural Query] --> VectorSearch[Dense Vector Search]
        UserQuery --> GraphExpansion[Sub-graph Expansion 1-3 Hops]
        VectorSearch --> RRF[Reciprocal Rank Fusion RRF]
        GraphExpansion --> RRF
        RRF --> ContradictionFilter[Contradiction & Provenance Traversal]
        ContradictionFilter --> AnswerSynthesis[LLM Answer Synthesis + Verified Citations]
    end
```

---

## 2. Ingestion & Extraction Modalities

| Modality | Extraction Engine | Extracted Features | Provenance Granularity |
| :--- | :--- | :--- | :--- |
| **Video** | PySceneDetect + OpenCV / FFmpeg | Visual keyframes, scene boundaries, visual embeddings | Millisecond start/end timestamps ($t_{\text{start}}, t_{\text{end}}$) |
| **Audio** | Faster-Whisper | Word/segment-level transcriptions, phoneme confidence | Millisecond speech intervals ($t_{\text{start}}, t_{\text{end}}$) |
| **Document** | PyMuPDF (fitz) | Section text, table blocks, figures, inline metadata | Document source + 1-indexed page number |
| **Image / OCR** | Tesseract + Bounding Box Parser | Normalized text, spatial coordinates $[x, y, w, h]$ | Bounding polygon + source image URI |

---

## 3. Mathematical Formulations

### 3.1 Temporal Overlap & Intersection-over-Union (IoU)
When linking concurrent evidence units (such as visual slides matching spoken audio):

Given two temporal intervals $I_1 = [s_1, e_1]$ and $I_2 = [s_2, e_2]$:

$$\text{Overlap}(I_1, I_2) = \max\left(0, \min(e_1, e_2) - \max(s_1, s_2)\right)$$

$$\text{IoU}(I_1, I_2) = \frac{\text{Overlap}(I_1, I_2)}{(e_1 - s_1) + (e_2 - s_2) - \text{Overlap}(I_1, I_2)}$$

### 3.2 Cross-Modal Candidate Scoring
Linking candidate pairs are scored through a weighted geometric linear combination:

$$S_{\text{candidate}}(u_1, u_2) = w_{\text{temp}} S_{\text{temp}}(u_1, u_2) + w_{\text{sem}} \cos\left(\vec{e}_{u_1}, \vec{e}_{u_2}\right) + w_{\text{ent}} \text{Jaccard}(E_{u_1}, E_{u_2})$$

Where:
- $S_{\text{temp}} = \exp\left(-\frac{|\Delta t|}{\tau}\right)$ evaluates temporal proximity decay with scale $\tau = 5.0\text{s}$.
- $\cos\left(\vec{e}_{u_1}, \vec{e}_{u_2}\right) = \frac{\vec{e}_{u_1} \cdot \vec{e}_{u_2}}{\|\vec{e}_{u_1}\|_2 \|\vec{e}_{u_2}\|_2}$ evaluates multimodal embedding cosine similarity.
- $\text{Jaccard}(E_{u_1}, E_{u_2}) = \frac{|E_{u_1} \cap E_{u_2}|}{|E_{u_1} \cup E_{u_2}|}$ measures shared named entities.
- Default weights: $w_{\text{temp}} = 0.35$, $w_{\text{sem}} = 0.45$, $w_{\text{ent}} = 0.20$.

### 3.3 Reciprocal Rank Fusion (RRF)
During retrieval, dense vector similarity rankings and graph traversal proximity rankings are merged using Reciprocal Rank Fusion:

$$\text{RRF}(d \in D) = \sum_{m \in M} w_m \cdot \frac{1}{k + \text{rank}_m(d)}$$

Where:
- $M = \{\text{vector}, \text{graph}, \text{temporal}\}$ is the set of retrieval modalities.
- $k$ is the smoothing constant (default: $60$).
- $w_m$ represents modality scoring weights ($\sum w_m = 1.0$).

---

## 4. Storage Schemas

### 4.1 PostgreSQL + pgvector Schema

```sql
CREATE TABLE sources (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    source_type VARCHAR(64) NOT NULL,
    file_path TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE evidence_units (
    id UUID PRIMARY KEY,
    source_id UUID REFERENCES sources(id) ON DELETE CASCADE,
    modality VARCHAR(32) NOT NULL,
    content_text TEXT,
    raw_locator TEXT,
    page_number INT,
    timestamp_start DOUBLE PRECISION,
    timestamp_end DOUBLE PRECISION,
    confidence REAL DEFAULT 1.0,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_evidence_embedding ON evidence_units USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_evidence_source ON evidence_units(source_id);
```

### 4.2 Neo4j Knowledge Graph Labeled Property Schema

- **Nodes**:
  - `(:EvidenceUnit {id, modality, timestamp_start, timestamp_end, confidence})`
  - `(:Entity {id, canonical_name, entity_type, aliases})`
  - `(:KnowledgeEvent {id, title, event_type, summary, timestamp_start, timestamp_end})`

- **Relationships**:
  - `(:EvidenceUnit)-[:MENTIONS {confidence}]->(:Entity)`
  - `(:EvidenceUnit)-[:PART_OF]->(:KnowledgeEvent)`
  - `(:EvidenceUnit)-[:TEMPORALLY_CO_OCCURS {iou}]->(:EvidenceUnit)`
  - `(:EvidenceUnit)-[:CONTRADICTS {severity, rationale}]->(:EvidenceUnit)`
  - `(:KnowledgeEvent)-[:PRECEDES {delay_seconds}]->(:KnowledgeEvent)`

---

## 5. Security & Isolation

- **Non-blocking API Architecture**: Uploads and heavy ML pipelines are processed asynchronously via background queues.
- **Strict Network Isolation**: Localhost IPv4 bindings (`127.0.0.1`) prevent cross-interface leakage.
- **Sanitized Error Handling**: Global exception interceptors catch and sanitize database error traces before JSON serialization.
- **Content Security & Safety**: File paths and extracted metadata are bound to strictly scoped directory trees.
