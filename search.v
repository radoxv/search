// Module search is the root module of radoxv/search (Phase 06 of the V6 ecosystem).
// It exposes library version parity, exact retrieval evaluation metrics (evaluate_at_k),
// explicit hybrid rank/score fusion (RRF and weighted linear combination), and a
// thread-safe HybridIndex composing search.fulltext and search.vector with cross-index
// atomicity and single-transaction storage.Store persistence.
// Layer 2: composes search.fulltext and search.vector.
module search

import base.context as bctx
import base.errors
import math
import search.fulltext
import search.vector
import storage
import storage.pages

// Library semantic version matching v.mod.
pub const version = '0.1.0'

// Fixed binary framing constants for SHYB atomic hybrid snapshots.
pub const hybrid_magic = [u8(`S`), `H`, `Y`, `B`]!
pub const hybrid_format_version = u16(1)

// Local stable error codes for root module search (110000..110099).
pub const err_invalid_config = 110001
pub const err_uninitialized = 110002
pub const err_closed = 110003
pub const err_invalid_id = 110004
pub const err_duplicate_id = 110005
pub const err_not_found = 110006
pub const err_invalid_options = 110007
pub const err_nan_or_inf = 110008
pub const err_limit_exceeded = 110009
pub const err_corrupt = 110010
pub const err_canceled = 110011
pub const err_deadline_exceeded = 110012
pub const err_invalid_context = 110013
pub const err_storage_failed = 110014

// EvalReport holds exact recall@k and precision@k counts against a ground-truth ID list.
pub struct EvalReport {
pub:
	recall_at_k    f64
	precision_at_k f64
	hit_count      int
	k              int
	relevant_count int
}

// evaluate_at_k computes exact IR recall@k = hit_count / relevant_ids.len (1.0 if both
// empty, 0.0 if relevant_ids is empty and retrieved is non-empty) and precision@k = hit_count / k
// over retrieved_ids[..min(k, len)] and relevant_ids. Rejects k <= 0 or duplicate IDs.
pub fn evaluate_at_k(retrieved_ids []u32, relevant_ids []u32, k int) !EvalReport {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// FusionMode selects how lexical hits and vector neighbors are combined.
// Zero value .unset fails closed.
pub enum FusionMode {
	unset
	rrf
	weighted_linear
}

// ScoreNormMode selects score normalization prior to weighted linear fusion.
// Zero value .unset fails closed.
pub enum ScoreNormMode {
	unset
	none_norm
	min_max
}

// TieBreakPolicy selects deterministic ordering for equal fused scores.
// Zero value .unset fails closed.
pub enum TieBreakPolicy {
	unset
	id_asc
	id_desc
}

// VectorBackend selects the explicit vector index backing a HybridIndex.
// Zero value .unset fails closed.
pub enum VectorBackend {
	unset
	flat_exact
	hnsw_ann
}

// TagFilterMode selects whether HybridIndex.search applies an exact Roaring tag filter.
// Zero value .unset fails closed.
pub enum TagFilterMode {
	unset
	none_filter
	exact_tag
}

// FusionConfig configures hybrid rank/score fusion without hidden defaults.
// Inactive mode fields must hold canonical zero values (.none_norm for .rrf, 0.0 rrf_k for .weighted_linear).
pub struct FusionConfig {
pub:
	mode           FusionMode
	rrf_k          f64
	lexical_weight f64
	vector_weight  f64
	score_norm     ScoreNormMode
	tie_break      TieBreakPolicy
}

// validate checks mode, weights, rrf_k, score_norm, and tie_break without mutating state.
pub fn (c FusionConfig) validate() ! {
	if c.mode == .unset || c.tie_break == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fusion policy enum is unset')
	}
	if math.is_nan(c.lexical_weight) || math.is_inf(c.lexical_weight, 0) || c.lexical_weight < 0.0
		|| math.is_nan(c.vector_weight) || math.is_inf(c.vector_weight, 0) || c.vector_weight < 0.0
		|| c.lexical_weight + c.vector_weight <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fusion weights must be finite, non-negative, and sum > 0')
	}
	if c.mode == .rrf {
		if math.is_nan(c.rrf_k) || math.is_inf(c.rrf_k, 0) || c.rrf_k <= 0.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'rrf_k must be finite and > 0')
		}
		if c.score_norm != .none_norm {
			return errors.new_literal(err_invalid_config, .invalid_input, 'rrf requires score_norm == none_norm')
		}
	} else if c.mode == .weighted_linear {
		if c.score_norm == .unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'weighted_linear requires explicit score_norm')
		}
		if math.is_nan(c.rrf_k) || math.is_inf(c.rrf_k, 0) || c.rrf_k != 0.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'weighted_linear requires rrf_k == 0')
		}
	}
}

// HybridHit represents one fused retrieval hit with 1-based modality ranks (0 if absent).
pub struct HybridHit {
pub:
	id           u32
	score        f64
	lexical_rank int
	vector_rank  int
}

// HybridResult owns the sorted top-k HybridHits returned by fuse() or HybridIndex.search().
// Call destroy() idempotently under -gc none.
pub struct HybridResult {
mut:
	hits        []HybridHit
	initialized bool
}

// is_valid reports whether r was initialized and not destroyed.
pub fn (r &HybridResult) is_valid() bool {
	return r.initialized
}

// len returns the number of fused hits in r.
pub fn (r &HybridResult) len() int {
	if !r.initialized {
		return 0
	}
	return r.hits.len
}

// at returns the hit at index, failing with err_not_found if out of range.
pub fn (r &HybridResult) at(index int) !HybridHit {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid result is uninitialized')
	}
	if index < 0 || index >= r.hits.len {
		return errors.new_literal(err_not_found, .not_found, 'hybrid hit index out of bounds')
	}
	return r.hits[index]
}

// hits_view returns a borrowed zero-copy slice of hits valid until destroy().
pub fn (r &HybridResult) hits_view() []HybridHit {
	if !r.initialized {
		return []HybridHit{}
	}
	return r.hits
}

// destroy frees owned hit storage. Strictly idempotent under -gc none.
pub fn (mut r HybridResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		r.hits.free()
	}
	r.hits = []HybridHit{}
	r.initialized = false
}

// fuse deterministically combines lexical BM25 hits and dense vector neighbors into top-k
// HybridHits according to cfg. Rejects k <= 0, invalid cfg, NaN/Inf scores, and duplicate IDs.
pub fn fuse(lexical []fulltext.SearchHit, dense []vector.Neighbor, k int, cfg FusionConfig) !HybridResult {
	cfg.validate()!
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// HybridDocument pairs a full-text document payload with its dense vector embedding under one ID.
pub struct HybridDocument {
pub:
	id        u32
	body      string
	tags      []string
	embedding []f64
}

// HybridConfig configures a unified HybridIndex. Zero value fails closed.
pub struct HybridConfig {
pub:
	fulltext       fulltext.IndexConfig
	vector_backend VectorBackend
	flat           vector.FlatConfig
	hnsw           vector.HnswConfig
	fusion         FusionConfig
}

// validate checks fulltext, selected vector backend (requiring unselected backend config to be
// zero-valued), and fusion configs without mutating state. Sub-module validation errors propagate verbatim.
pub fn (c HybridConfig) validate() ! {
	c.fulltext.validate()!
	c.fusion.validate()!
	match c.vector_backend {
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'vector_backend is unset')
		}
		.flat_exact {
			if c.hnsw != vector.HnswConfig{} {
				return errors.new_literal(err_invalid_config, .invalid_input, 'flat_exact backend forbids non-zero hnsw config')
			}
			c.flat.validate()!
		}
		.hnsw_ann {
			if c.flat != vector.FlatConfig{} {
				return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw_ann backend forbids non-zero flat config')
			}
			c.hnsw.validate()!
		}
	}
}

// HybridSearchOptions configures candidate depths, multi-term mode, HNSW beam width,
// and explicit tag filtering for HybridIndex.search(). Zero value fails closed.
pub struct HybridSearchOptions {
pub:
	top_k              int
	lexical_candidates int
	vector_candidates  int
	multi_term         fulltext.MultiTermMode
	hnsw_ef_search     int
	tag_filter         TagFilterMode
	filter_tag         string
}

// validate checks candidate depths, multi_term mode, and tag_filter consistency.
// Backend-specific hnsw_ef_search requirements are additionally checked by HybridIndex.search().
pub fn (o HybridSearchOptions) validate() ! {
	if o.top_k < 1 || o.lexical_candidates < o.top_k || o.vector_candidates < o.top_k {
		return errors.new_literal(err_invalid_options, .invalid_input, 'candidate limits must be >= top_k >= 1')
	}
	if o.multi_term == .unset || o.tag_filter == .unset {
		return errors.new_literal(err_invalid_options, .invalid_input, 'multi_term or tag_filter mode is unset')
	}
	if o.hnsw_ef_search < 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'hnsw_ef_search must be >= 0')
	}
	if o.tag_filter == .none_filter && o.filter_tag.len != 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'filter_tag must be empty when tag_filter is none_filter')
	}
	if o.tag_filter == .exact_tag && o.filter_tag.len == 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'exact_tag filter requires non-empty filter_tag')
	}
}

// HybridStats reports descriptive counts and memory accounting across both sub-indexes.
pub struct HybridStats {
pub:
	doc_count             int
	term_count            int
	vector_count          int
	tombstone_count       int
	revision              u64
	fulltext_memory_bytes u64
	vector_memory_bytes   u64
}

// HybridIndex is a ref-counted, mutex-protected index combining fulltext.Index and
// vector.FlatIndex or vector.HnswIndex with two-phase cross-index atomicity and single-key
// SHYB transactional persistence. Shared closed state lives in shared heap state.
pub struct HybridIndex {
mut:
	initialized bool
}

// new_hybrid_index validates cfg and constructs an empty HybridIndex.
pub fn new_hybrid_index(cfg HybridConfig) !HybridIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (h &HybridIndex) clone_handle() !HybridIndex {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// is_valid reports whether h is initialized and not destroyed.
pub fn (h &HybridIndex) is_valid() bool {
	return h.initialized
}

// add strictly inserts doc into both fulltext and vector sub-indexes via two-phase prepare/commit.
pub fn (mut h HybridIndex) add(doc HybridDocument) ! {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'document id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// upsert inserts or atomically replaces doc across both sub-indexes via two-phase prepare/commit,
// preserving previous terms, positions, tags, scores, embedding, revision, and budget on failure.
pub fn (mut h HybridIndex) upsert(doc HybridDocument) ! {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'document id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// remove deletes id from both sub-indexes consistently, returning vector.RemoveResult.
pub fn (mut h HybridIndex) remove(id u32) !vector.RemoveResult {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'document id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// compact reclaims tombstoned HNSW slots and memory budget leases (returns 0 on flat_exact).
pub fn (mut h HybridIndex) compact(ctx &bctx.Context) !int {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// contains reports whether id is present in the hybrid index.
pub fn (h &HybridIndex) contains(id u32) bool {
	return false
}

// len returns the count of indexed hybrid documents.
pub fn (h &HybridIndex) len() int {
	return 0
}

// stats returns descriptive counts, revision, tombstones, and memory usage across both sub-indexes.
pub fn (h &HybridIndex) stats() HybridStats {
	return HybridStats{}
}

// fulltext_stats returns descriptive statistics from the underlying full-text index.
pub fn (h &HybridIndex) fulltext_stats() fulltext.IndexStats {
	return fulltext.IndexStats{}
}

// search executes lexical and dense retrieval (with explicit TagFilterMode)
// and fuses both rankings via cfg.fusion.
pub fn (h &HybridIndex) search(ctx &bctx.Context, raw_query string, query_vec []f64, opts HybridSearchOptions) !HybridResult {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// encode_bytes serializes both sub-indexes into a single atomic CRC32C-framed SHYB envelope.
pub fn (h &HybridIndex) encode_bytes() ![]u8 {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// decode_hybrid_bytes validates an SHYB envelope, both child snapshots, and exact ID parity.
pub fn decode_hybrid_bytes(raw []u8, cfg HybridConfig) !HybridIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// save_to_store atomically persists the single SHYB envelope under key inside one storage.Transaction.
pub fn (h &HybridIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// load_from_store loads and validates an SHYB envelope from st under key against cfg.
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HybridConfig) !HybridIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// close marks the shared hybrid index state closed across all cloned handles; idempotent.
pub fn (mut h HybridIndex) close() ! {
	if !h.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
}

// destroy releases this handle's reference and underlying sub-indexes on final release.
pub fn (mut h HybridIndex) destroy() {
	if !h.initialized {
		return
	}
	h.initialized = false
}
