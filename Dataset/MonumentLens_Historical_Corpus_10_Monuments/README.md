# MonumentLens — 10-Monument Historical Text Corpus

This starter corpus matches the folder labels in the user's dataset and provides one historical passage per monument, aliases, metadata, source URLs, confidence flags, and reusable question templates.

## Files
- `corpus/monument_corpus.json`: structured records and source notes.
- `corpus/monument_passages.jsonl`: retrieval-ready JSONL documents.
- `metadata/monument_historical_corpus.csv`: spreadsheet-friendly corpus.
- `metadata/qa_templates.csv`: five question templates per monument.
- `SOURCES.md`: source register and caveats.
- `notebooks/01_Inspect_Historical_Corpus.ipynb`: notebook to load and inspect the corpus.

## Important
This is a first draft, not a fully verified academic knowledge base. Some records have only a broad official portal rather than a monument-specific source and are marked medium confidence. Verify all claims and replace broad links before final evaluation. Each image's license/creator should be tracked separately in an image manifest. One passage per site is a baseline for a RAG smoke test; a stronger corpus should contain several independently sourced passages per monument.
