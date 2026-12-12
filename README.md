# search

[![CI](https://github.com/radoxv/search/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/search/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Explicit-policy full-text and vector retrieval library for **V**: versioned
Unicode text analysis, an inverted full-text index backed by Roaring bitmaps,
composable boolean and phrase queries, deterministic BM25 ranking, exact
nearest-neighbor (`FlatIndex`) and HNSW ANN (`HnswIndex`) vector search with
explicit metrics, zero-norm handling, Roaring bitmap filtering, and tombstone
compaction, Product Quantization (`QuantizedIndex` with ADC), hybrid
RRF/weighted fusion (`HybridIndex`), and transactional `storage.Store` snapshot
persistence.

- **Mechanism separated from policy:** tokenizer mode, Unicode normalization,
  case folding, BM25 parameters, IDF mode, tie-break order, vector metric,
  input normalization, zero-norm handling, HNSW graph parameters, PQ subspace
  counts, fusion weights, capacity ceilings, and memory budgets are always
  supplied explicitly. Zero values and `.unset` enums fail closed.
- **Explicit lifecycle (GC default & `-gc none`):** owning indexes, queries,
  token streams, snapshots, and search results release heap memory idempotently
  via `close()` / `destroy()`, verified for 0 leaks under GCC ASan/LSan/UBSan
  (`make lsan`) and 0 data races under ThreadSanitizer (`make tsan`).
- **Honest retrieval guarantees:** `FlatIndex` provides the exact brute-force
  reference oracle; `HnswIndex` and `QuantizedIndex` are approximate indexes
  whose `recall@k` is measured against `FlatIndex` on seeded corpora rather
  than claimed as exact. Text analysis uses pinned Unicode 16.0.0 normalization
  from `codec.text` and explicitly documents its scope outside full CLDR/ICU
  dictionary segmentation.
- **Acyclic Phase-06 DAG & progressive dogfooding:** runtime dependencies are
  strictly confined to [`radoxv/codec`](https://github.com/radoxv/codec),
  [`radoxv/kernels`](https://github.com/radoxv/kernels), and
  [`radoxv/storage`](https://github.com/radoxv/storage) (plus their transitive
  lower layers [`radoxv/base`](https://github.com/radoxv/base),
  [`radoxv/memory`](https://github.com/radoxv/memory),
  [`radoxv/collections`](https://github.com/radoxv/collections), and
  [`radoxv/tasks`](https://github.com/radoxv/tasks)), audited by
  `python3 tools/check_imports.py` and pinned in
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Installation

Add `search` and its upstream runtime dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/search',
		'https://github.com/radoxv/storage',
		'https://github.com/radoxv/codec',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/tasks',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Index documents in a BM25 inverted index and an exact vector index, run a
lexical query and a nearest-neighbor query, and fuse both rankings with
Reciprocal Rank Fusion under `-gc none`.

```v
module main

import base.context as bctx
import base.errors
import codec
import collections.hash
import kernels
import search
import search.analyzer
import search.fulltext
import search.vector

fn run() ! {
	az_cfg := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .unicode_word
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    64
		max_tokens_per_doc: 64
		max_input_bytes:    4096
		max_output_bytes:   8192
		max_combining_run:  16
		max_stopwords:      0
		stopword_seed:      hash.HashSeed{
			k0: 1
			k1: 2
		}
	}

	mut ft := fulltext.new_index(fulltext.IndexConfig{
		analyzer:            az_cfg
		positions:           .with_positions
		bm25:                fulltext.Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           .doc_id_asc
		max_docs:            64
		max_terms:           256
		max_tags:            32
		query_limits:        fulltext.QueryLimits{
			max_nodes:      32
			max_depth:      8
			max_text_bytes: 1024
		}
		max_containers:      16
		memory_budget_bytes: 1048576
		hash_seed:           hash.HashSeed{
			k0: 3
			k1: 4
		}
		checksum:            codec.ChecksumPolicy.crc32c
	})!
	defer {
		ft.destroy()
	}

	ft.add(fulltext.Document{
		id:   1
		body: 'boiler temperature sensor alert'
	})!
	ft.add(fulltext.Document{
		id:   2
		body: 'ambient humidity log'
	})!

	mut vec_idx := vector.new_flat_index(vector.FlatConfig{
		dim:                 2
		metric:              .cosine
		fp_mode:             kernels.FpMode.strict
		normalize:           .l2_normalize
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         64
		max_containers:      16
		memory_budget_bytes: 65536
		checksum:            codec.ChecksumPolicy.crc32c
	})!
	defer {
		vec_idx.destroy()
	}

	v1 := [0.9, 0.1]
	defer {
		unsafe { v1.free() }
	}
	v2 := [0.1, 0.9]
	defer {
		unsafe { v2.free() }
	}
	qvec := [1.0, 0.0]
	defer {
		unsafe { qvec.free() }
	}

	vec_idx.add(1, v1)!
	vec_idx.add(2, v2)!

	ctx := bctx.background()
	mut lex_res := ft.search_text(&ctx, 'temperature', .all_terms, fulltext.SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	defer {
		lex_res.destroy()
	}

	mut vec_res := vec_idx.nearest(&ctx, qvec, 2)!
	defer {
		vec_res.destroy()
	}

	mut fused := search.fuse(lex_res.hits_view(), vec_res.neighbors_view(), 2, search.FusionConfig{
		mode:           .rrf
		rrf_k:          60.0
		lexical_weight: 1.0
		vector_weight:  1.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	})!
	defer {
		fused.destroy()
	}
	assert fused.len() == 2
	top := fused.at(0)!
	assert top.id == 1
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('search quick start failed')
		exit(1)
	}
}
```

See the [runnable example](examples/basic/main.v) covering all 5 modules
(`search.analyzer`, `search.fulltext`, `search.vector`, `search.quantize`, and
root `search` hybrid fusion + transactional `storage.Store` persistence).

## Modules

| Module | Import | V6 Surface | Use it for |
| --- | --- | --- | --- |
| [Search](docs/modules/search.md) | `import search` | `search` + `vectorsearch` | `version`, `evaluate_at_k` (`recall@k`/`precision@k`), RRF & weighted linear `fuse`, and transactional `HybridIndex` |
| [Analyzer](docs/modules/analyzer.md) | `import search.analyzer` | `search` | Versioned Unicode `Analyzer`, canonical `fingerprint()`, tokenization, case folding, bounded stopwords, contiguous `TokenStream` / error-atomic `analyze_into` |
| [Full-Text](docs/modules/fulltext.md) | `import search.fulltext` | `search` | Thread-safe inverted `Index` with Roaring `Bitmap` postings, composable boolean/phrase/tag `Query`, Okapi BM25 `Ranker`, isolated `Snapshot`, `storage.Store` persistence |
| [Vector](docs/modules/vector.md) | `import search.vector` | `vectorsearch` | Explicit `Metric` (L2²/L2/cosine/dot + zero-norm policy), exact `FlatIndex` oracle, thread-safe `HnswIndex` with Roaring filters & tombstone `compact`, `recall_at_k`/`precision_at_k` |
| [Quantize](docs/modules/quantize.md) | `import search.quantize` | `vectorsearch` | Product Quantization `QuantizedIndex` with seeded k-means++ training, `encode_into`/`reconstruct_into`, ADC top-k search, Roaring filters, and `storage.Store` persistence |

## Documentation

- [Architecture and acyclic DAG](docs/architecture.md) · [API design standard](docs/api-design.md)
- [Ownership, lifetime (`-gc none`), concurrency, and error atomicity](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing strategy](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Verification & Development

Pinned compiler, dependency, linter, and DRIFT versions live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`v_deps`),
[`vlint.toml`](vlint.toml), and
[`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 54 cases). Check out or install the pinned upstream `radoxv/*`
dependencies in `~/.vmodules` or as sibling directories.

```sh
export V_C_ERROR_BUG_REPORT_DISABLED=1
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, TSan, lint, DRIFT with mutants, bridge provenance
make package # deterministic source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, `ext-probe`, Linux sanitizer and `vlint`
checks, and DRIFT contract checks via the shared reusable workflow. The local
DRIFT gate is separate from protected release governance; see
[docs/governance.md](docs/governance.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT License ([`LICENSE`](LICENSE)).
