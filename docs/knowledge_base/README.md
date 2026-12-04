# Maintenance Knowledge Base (Stage 13 corpus)

This folder is the document corpus indexed by the Maintenance Intelligence
assistant (`src/rag`). Every `*.md` file here except this README is split into
sections at `##` headings, and each section becomes one retrievable chunk.

> **Illustrative content.** These documents were written for this portfolio
> project to demonstrate the retrieval pipeline on the NASA C-MAPSS FD001
> scenario (turbofan, single operating condition, HPC degradation fault mode).
> They are **not** OEM manuals and must not be used to maintain real equipment.
> In a real deployment, replace them with the site's approved manuals and SOPs.

## File format

Each file starts with a front-matter block:

```
---
doc_id: SOP-HPC-001
title: High-Pressure Compressor Degradation Response
category: procedure
tags: hpc, compressor, s_3, s_4, s_7, s_11, s_12
---
```

- `doc_id` is used in citations, e.g. `[SOP-HPC-001 §Inspection steps]`.
- `tags` are added to every chunk's searchable text, so sensor names
  (`s_11`) and subsystems (`hpc`) in a query match the right procedures.

To add a document, drop a new `.md` file here and restart the API (the index is
built at startup and takes well under a second for a corpus this size).
