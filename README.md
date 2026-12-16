# search

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/search/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/search/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Full-text, fuzzy, and vector retrieval for V: versioned Unicode text analysis,
BM25 inverted indexes over Roaring bitmaps with galloping positional skips and
opt-in Block-Max WAND, exact fuzzy scanning plus Levenshtein automaton trie,
q-gram, SymSpell, and BK-Tree indexes, exact batched (`FlatIndex`) and
selectivity-adaptive filtered HNSW nearest neighbors, Product Quantization and
RaBitQ randomized binary quantization with exact reranking, RRF/weighted hybrid
fusion, and `storage.Store` persistence.

- **Configurable ranking & metrics:** tokenizer rules, BM25 parameters, vector metric, zero-norm handling, HNSW parameters, PQ subspaces, and fusion weights are passed explicitly; `.unset` values return errors.
- **Exact oracle alongside ANN:** `HnswIndex` and `QuantizedIndex` are approximate indexes evaluated by measured `recall@k` against `FlatIndex`, never claimed exact.
- **GC and `-gc none`:** indexes, queries, and results release memory via `close()`/`destroy()`; Linux CI runs ASan/LSan/UBSan and TSan.

## Installation

Add `search` and its dependencies to your `v.mod` (exact tested refs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Index two documents in a BM25 full-text index and an exact vector index, then
fuse both rankings with Reciprocal Rank Fusion:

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
	mut ft := fulltext.new_index(fulltext.IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version: .v1, tokenizer: .unicode_word, normalize: .nfc, case_fold: .ascii_lower
			min_token_bytes: 1, max_token_bytes: 64, max_tokens_per_doc: 64
			max_input_bytes: 4096, max_output_bytes: 8192, max_combining_run: 16
			stopword_seed: hash.HashSeed{ k0: 1, k1: 2 }
		}
		positions:           .with_positions
		bm25:                fulltext.Bm25Params{ k1: 1.2, b: 0.75, idf_mode: .lucene_non_negative }
		tie_break:           .doc_id_asc
		max_docs:            64
		max_terms:           256
		max_tags:            32
		query_limits:        fulltext.QueryLimits{ max_nodes: 32, max_depth: 8, max_text_bytes: 1024 }
		max_containers:      16
		memory_budget_bytes: 1048576
		hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		checksum:            codec.ChecksumPolicy.crc32c
	})!
	defer {
		ft.destroy()
	}
	ft.add(fulltext.Document{ id: 1, body: 'boiler temperature sensor alert' })!
	ft.add(fulltext.Document{ id: 2, body: 'ambient humidity log' })!

	mut vec_idx := vector.new_flat_index(vector.FlatConfig{
		dim: 2, metric: .cosine, fp_mode: kernels.FpMode.strict, normalize: .l2_normalize
		zero_norm: .reject, tie_break: .id_asc, max_vectors: 64, max_containers: 16
		memory_budget_bytes: 65536, checksum: codec.ChecksumPolicy.crc32c
	})!
	defer {
		vec_idx.destroy()
	}
	vec_idx.add(1, [0.9, 0.1])!
	vec_idx.add(2, [0.1, 0.9])!

	ctx := bctx.background()
	mut lex_res := ft.search_text(&ctx, 'temperature', .all_terms, fulltext.SearchOptions{
		top_k: 5, threshold: .none_threshold
	})!
	defer {
		lex_res.destroy()
	}
	mut vec_res := vec_idx.nearest(&ctx, [1.0, 0.0], 2)!
	defer {
		vec_res.destroy()
	}
	mut fused := search.fuse(lex_res.hits_view(), vec_res.neighbors_view(), 2, search.FusionConfig{
		mode: .rrf, rrf_k: 60.0, lexical_weight: 1.0, vector_weight: 1.0
		score_norm: .none_norm, tie_break: .id_asc
	})!
	defer {
		fused.destroy()
	}
	assert fused.len() == 2 && fused.at(0)!.id == 1
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('search quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/main.v`](examples/basic/main.v) for HNSW, product
quantization, and `storage.Store` persistence (verified leak-free under
`-gc none` with `make lsan`).

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Search](docs/modules/search.md) | `import search` | `evaluate_at_k` (`recall@k`/`precision@k`), RRF and weighted `fuse`, transactional `HybridIndex` |
| [Analyzer](docs/modules/analyzer.md) | `import search.analyzer` | Versioned Unicode `Analyzer` (`.u16_0` / `.u18_0`), `fingerprint_for()`, tokenization, case folding, bounded stopwords, `TokenStream` |
| [Full-Text](docs/modules/fulltext.md) | `import search.fulltext` | Thread-safe inverted `Index` with Roaring postings, galloping phrase queries, BM25 + opt-in Block-Max WAND (`CountMode`), `Snapshot`, SFTS v1/v2, `ShadowBuilder` migration contract |
| [Fuzzy](docs/modules/fuzzy.md) | `import search.fuzzy` | Exact fuzzy retrieval over `.bytes`/`.codepoints`/`.graphemes`: `Index` scan, `TrieIndex` (Levenshtein automaton `k<=2`), `QGramIndex`, `DeleteIndex` (SymSpell), and `BkTreeIndex` |
| [Vector](docs/modules/vector.md) | `import search.vector` | `Metric` (L2²/L2/cosine/dot), exact `FlatIndex` (single + cache-tiled `nearest_batch`), thread-safe `HnswIndex` with selectivity-adaptive filtered search and `compact` |
| [Quantize](docs/modules/quantize.md) | `import search.quantize` | Product Quantization `QuantizedIndex` (k-means++/ADC) and `RabitqIndex` (randomized FWHT binary quantization + exact top-M rerank) with `storage.Store` snapshots |

## Scope & Limits

- **Approximate vs exact:** `HnswIndex` and `QuantizedIndex` trade exactness for speed and memory; measure `recall@k` against `FlatIndex` for your corpus. `fuzzy.Index` is exact top-k Levenshtein.
- **Unicode segmentation & shadow rebuilds:** text analysis supports frozen Unicode 16.0.0 and explicit Unicode 18.0.0 profiles from `codec.text` without bundling full CLDR/ICU dictionary segmentation; cross-profile SFTS shadow rebuilds require a consumer-owned raw-document source and mutation/deletion journal (`fulltext.ShadowBuilder`).

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership, Lifetime & Concurrency](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (6 contracts / 79
cases). Install dependencies in `~/.vmodules` or as sibling
checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate (includes lsan + tsan)
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make tsan`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan and TSan checks,
`vlint`, and DRIFT schema validation. The mutation-backed DRIFT gate runs
locally and on protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
