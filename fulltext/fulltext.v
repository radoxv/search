// Module fulltext implements the V6 `search` surface: a thread-safe inverted index
// backed by Roaring collections.bitset.Bitmap postings and tag filters, composable
// boolean/phrase/tag queries, deterministic Okapi BM25 ranking with explicit IDF and
// tie-break policies, isolated point-in-time Snapshots, memory budgets, and SFTS
// CRC32C persistence via storage.Store.
// Layer 1: imports search.analyzer only within search.*.
module fulltext

import base.context as bctx
import base.errors
import base.resources
import codec
import codec.text as ctext
import collections.bitset
import collections.hash
import math
import search.analyzer
import sync.stdatomic

// Fixed binary framing constants for SFTS snapshots.
pub const fulltext_magic = [u8(`S`), `F`, `T`, `S`]!
pub const fulltext_format_version = u16(1)
pub const fulltext_format_version_v2 = u16(2)

// Local stable error codes for module search.fulltext (110200..110299).
pub const err_invalid_config = 110201
pub const err_uninitialized = 110202
pub const err_closed = 110203
pub const err_invalid_doc_id = 110204
pub const err_duplicate_doc = 110205
pub const err_not_found = 110206
pub const err_invalid_query = 110207
pub const err_limit_exceeded = 110208
pub const err_unsupported = 110209
pub const err_corrupt = 110210
pub const err_analyzer_mismatch = 110211
pub const err_canceled = 110212
pub const err_deadline_exceeded = 110213
pub const err_invalid_context = 110214
pub const err_invalid_utf8 = 110215
pub const err_storage_failed = 110216
pub const err_migration_conflict = 110217

// RemoveResult reports whether a remove() call deleted an existing document.
// Returning a struct rather than !bool avoids V 0.5.3 -gc none narrow-scalar memdup leaks.
pub struct RemoveResult {
pub:
	removed bool
}

// ScoreThresholdMode selects whether BM25 search applies an explicit minimum score cutoff.
// Zero value .unset fails closed.
pub enum ScoreThresholdMode {
	unset
	none_threshold
	min_score
}

// QueryLimits explicitly bounds AST nodes, nesting depth, and total query text bytes.
// Zero value fails closed on validate().
pub struct QueryLimits {
pub:
	max_nodes      int
	max_depth      int
	max_text_bytes int
}

// validate checks that all QueryLimits bounds are strictly positive.
pub fn (l QueryLimits) validate() ! {
	if l.max_nodes < 1 || l.max_depth < 1 || l.max_text_bytes < 1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'query limits must be >= 1')
	}
}

struct PreparedTerm {
mut:
	text      []u8
	tf        int
	positions []int
}

// PreparedDoc holds an analyzed, pre-validated, budget-reserved add/upsert staged for atomic commit.
// Call destroy() idempotently if not committed.
pub struct PreparedDoc {
mut:
	doc_id      DocId
	doc_len     int
	terms       []PreparedTerm
	tags        [][]u8
	lease       resources.Lease
	has_lease   bool
	new_bytes   u64
	is_upsert   bool
	index_id    u64
	expected_rv u64
	initialized bool
}

// is_valid reports whether p holds a live uncommitted staged document write.
pub fn (p &PreparedDoc) is_valid() bool {
	return p.initialized
}

// destroy releases any uncommitted staged allocations and budget reservations idempotently.
pub fn (mut p PreparedDoc) destroy() {
	if !p.initialized {
		return
	}
	if p.has_lease {
		p.lease.close()
		p.has_lease = false
	}
	for mut t in p.terms {
		unsafe {
			if t.text.cap > 0 {
				t.text.free()
			}
			if t.positions.cap > 0 {
				t.positions.free()
			}
		}
	}
	unsafe {
		if p.terms.cap > 0 {
			p.terms.free()
		}
	}
	for mut tg in p.tags {
		unsafe {
			if tg.cap > 0 {
				tg.free()
			}
		}
	}
	unsafe {
		if p.tags.cap > 0 {
			p.tags.free()
		}
	}
	p.terms = []PreparedTerm{}
	p.tags = [][]u8{}
	p.doc_id = 0
	p.doc_len = 0
	p.new_bytes = 0
	p.index_id = 0
	p.expected_rv = 0
	p.initialized = false
}

// DocId uniquely identifies a document in the inverted index (0 is invalid).
pub type DocId = u32

// PositionsPolicy selects whether postings store term frequencies only or token positions.
// Zero value .unset fails closed.
pub enum PositionsPolicy {
	unset
	term_freq_only
	with_positions
}

// IdfMode selects the exact BM25 inverse-document-frequency formula.
// Zero value .unset fails closed.
pub enum IdfMode {
	unset
	lucene_non_negative
	robertson_classic
}

// TieBreakPolicy selects deterministic ordering for equal BM25 scores.
// Zero value .unset fails closed.
pub enum TieBreakPolicy {
	unset
	doc_id_asc
	doc_id_desc
}

// MultiTermMode selects AND vs OR combination for analyzed raw text queries.
// Zero value .unset fails closed.
pub enum MultiTermMode {
	unset
	all_terms
	any_term
}

// CountMode selects exact post-threshold match counting (.exact_total, default) vs
// Block-Max WAND top-k retrieval (.top_k_upper_bound) with an explicit upper bound on
// total_matched(). Default .exact_total preserves 100% existing contract parity.
pub enum CountMode {
	exact_total
	top_k_upper_bound
}

// QueryKind identifies a node in the flat boolean/phrase/tag Query AST.
// Zero value .unset fails closed.
pub enum QueryKind {
	unset
	term_q
	phrase_q
	tag_q
	and_q
	or_q
	not_q
}

// Bm25Params configures Okapi BM25 term-frequency saturation (k1), length normalization (b),
// and inverse-document-frequency formula (idf_mode). Zero value fails closed.
pub struct Bm25Params {
pub:
	k1       f64
	b        f64
	idf_mode IdfMode
}

// validate checks finiteness and valid bounds of k1 (>= 0), b ([0, 1]), and idf_mode.
pub fn (p Bm25Params) validate() ! {
	if p.idf_mode == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'bm25 idf_mode is unset')
	}
	if math.is_nan(p.k1) || math.is_inf(p.k1, 0) || p.k1 < 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'bm25 k1 must be finite and >= 0')
	}
	if math.is_nan(p.b) || math.is_inf(p.b, 0) || p.b < 0.0 || p.b > 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'bm25 b must be finite in [0, 1]')
	}
}

// Ranker is a pure deterministic Okapi BM25 scorer with explicit TieBreakPolicy.
pub struct Ranker {
	params      Bm25Params
	tie_break   TieBreakPolicy
	initialized bool
}

// new_ranker validates params and tie_break and constructs a Ranker.
pub fn new_ranker(params Bm25Params, tie_break TieBreakPolicy) !Ranker {
	params.validate()!
	if tie_break == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ranker tie_break is unset')
	}
	return Ranker{
		params:      params
		tie_break:   tie_break
		initialized: true
	}
}

// is_valid reports whether r was constructed via new_ranker.
pub fn (r Ranker) is_valid() bool {
	return r.initialized
}

// idf computes the configured BM25 IDF value for (doc_freq, total_docs).
pub fn (r Ranker) idf(doc_freq int, total_docs int) !f64 {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ranker is uninitialized')
	}
	if total_docs <= 0 || doc_freq < 0 || doc_freq > total_docs {
		return errors.new_literal(err_invalid_query, .invalid_input, 'invalid doc_freq or total_docs for idf')
	}
	if doc_freq == 0 {
		return 0.0
	}
	n := f64(total_docs)
	df := f64(doc_freq)
	return match r.params.idf_mode {
		.lucene_non_negative {
			math.log(1.0 + (n - df + 0.5) / (df + 0.5))
		}
		.robertson_classic {
			math.log((n - df + 0.5) / (df + 0.5))
		}
		.unset {
			return errors.new_literal(err_uninitialized, .invalid_input, 'ranker idf_mode is unset')
		}
	}
}

// score_term computes the exact Okapi BM25 contribution of one term in one document.
pub fn (r Ranker) score_term(term_freq int, doc_len int, avg_doc_len f64, doc_freq int, total_docs int) !f64 {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ranker is uninitialized')
	}
	if term_freq < 0 || doc_len < 0 || total_docs <= 0 || doc_freq < 0 || doc_freq > total_docs
		|| !math.is_finite(avg_doc_len) || avg_doc_len < 0.0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'invalid bm25 score_term arguments')
	}
	if term_freq == 0 || doc_freq == 0 {
		return 0.0
	}
	if avg_doc_len <= 0.0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'avg_doc_len must be > 0 when term_freq > 0')
	}
	idf_val := r.idf(doc_freq, total_docs)!
	tf := f64(term_freq)
	dl := f64(doc_len)
	k1 := r.params.k1
	b := r.params.b
	dl_norm := 1.0 - b + b * dl / avg_doc_len
	mut score := 0.0
	if k1 > 1.0 {
		score = idf_val * (tf * (1.0 + 1.0 / k1)) / (tf / k1 + dl_norm)
	} else {
		score = idf_val * (tf * (k1 + 1.0)) / (tf + k1 * dl_norm)
	}
	if !math.is_finite(score) {
		return errors.new_literal(err_invalid_query, .invalid_input, 'non-finite bm25 score')
	}
	return score
}

// compare_hits defines a checked total order (-1, 0, 1): higher score first, -0.0 == +0.0
// treated as a numeric tie, then explicit tie_break. Rejects uninitialized Ranker or NaN.
pub fn (r Ranker) compare_hits(a SearchHit, b SearchHit) !int {
	if !r.initialized || r.tie_break == .unset {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ranker is uninitialized')
	}
	if math.is_nan(a.score) || math.is_nan(b.score) {
		return errors.new_literal(err_invalid_query, .invalid_input, 'cannot compare NaN hit scores')
	}
	if a.score > b.score {
		return -1
	}
	if a.score < b.score {
		return 1
	}
	if a.doc_id == b.doc_id {
		return 0
	}
	return match r.tie_break {
		.doc_id_asc {
			if a.doc_id < b.doc_id { -1 } else { 1 }
		}
		.doc_id_desc {
			if a.doc_id > b.doc_id { -1 } else { 1 }
		}
		.unset {
			return errors.new_literal(err_uninitialized, .invalid_input, 'ranker tie_break is unset')
		}
	}
}

// Document is the borrowed input payload passed to Index.add or Index.upsert.
// Caller retains ownership of body and tags; Index deep-copies all retained data.
pub struct Document {
pub:
	id   DocId
	body string
	tags []string
}

// IndexConfig configures a fulltext.Index. Zero value fails closed.
pub struct IndexConfig {
pub:
	analyzer            analyzer.AnalyzerConfig
	positions           PositionsPolicy
	bm25                Bm25Params
	tie_break           TieBreakPolicy
	max_docs            int
	max_terms           int
	max_tags            int
	query_limits        QueryLimits
	max_containers      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
	checksum            codec.ChecksumPolicy
}

// validate checks every IndexConfig sub-config, policy enum, checksum (.crc32c), and bound.
pub fn (c IndexConfig) validate() ! {
	c.analyzer.validate() or { return map_analyzer_err(err) }
	c.bm25.validate()!
	c.query_limits.validate()!
	if c.positions == .unset || c.tie_break == .unset || c.checksum == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fulltext policy enum is unset')
	}
	if c.checksum != .crc32c {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fulltext index requires crc32c checksum policy')
	}
	if c.max_docs < 1 || c.max_terms < 1 || c.max_tags < 1 || c.max_containers < 1
		|| c.max_containers > 65536 || c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fulltext bounds out of range')
	}
}

// SearchOptions configures top-k cap, explicit score threshold policy, and match count mode.
// Zero value fails closed because threshold == .unset; count_mode defaults to .exact_total.
pub struct SearchOptions {
pub:
	top_k      int
	threshold  ScoreThresholdMode
	min_score  f64
	count_mode CountMode
}

// validate checks top_k >= 1, explicit threshold mode, consistent min_score, and valid count_mode.
pub fn (o SearchOptions) validate() ! {
	if o.top_k < 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'top_k must be >= 1')
	}
	if o.threshold == .unset {
		return errors.new_literal(err_invalid_query, .invalid_input, 'search score threshold mode is unset')
	}
	if math.is_nan(o.min_score) || math.is_inf(o.min_score, 0) {
		return errors.new_literal(err_invalid_query, .invalid_input, 'min_score must be finite')
	}
	if o.threshold == .none_threshold && o.min_score != 0.0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'min_score must be 0 when threshold is none_threshold')
	}
	if o.count_mode != .exact_total && o.count_mode != .top_k_upper_bound {
		return errors.new_literal(err_invalid_query, .invalid_input, 'invalid count_mode')
	}
}

// SearchHit represents one ranked document match.
pub struct SearchHit {
pub:
	doc_id        DocId
	score         f64
	matched_terms int
}

// SearchResult owns the sorted top-k SearchHits and match metadata.
// Call destroy() idempotently under -gc none.
pub struct SearchResult {
mut:
	hits        []SearchHit
	matched     int
	evaluated   int
	exact_count bool
	rev         u64
	initialized bool
}

// is_valid reports whether r was initialized and not destroyed.
pub fn (r &SearchResult) is_valid() bool {
	return r.initialized
}

// len returns the number of hits retained (<= top_k).
pub fn (r &SearchResult) len() int {
	if !r.initialized {
		return 0
	}
	return r.hits.len
}

// total_matched returns the total number of documents matching the query before top_k truncation
// when is_total_matched_exact() is true, or a guaranteed upper bound when Block-Max WAND skipped blocks.
pub fn (r &SearchResult) total_matched() int {
	if !r.initialized {
		return 0
	}
	return r.matched
}

// is_total_matched_exact reports whether total_matched() is an exact post-threshold count
// (.exact_total or non-skipping path) vs an upper bound (.top_k_upper_bound with BMW skipping).
pub fn (r &SearchResult) is_total_matched_exact() bool {
	if !r.initialized {
		return false
	}
	return r.exact_count
}

// docs_evaluated returns the number of candidate documents whose BM25 scores were evaluated.
pub fn (r &SearchResult) docs_evaluated() int {
	if !r.initialized {
		return 0
	}
	return r.evaluated
}

// snapshot_rev returns the index revision observed when this result was computed.
pub fn (r &SearchResult) snapshot_rev() u64 {
	if !r.initialized {
		return 0
	}
	return r.rev
}

// at returns the hit at index, failing with err_not_found if out of range.
pub fn (r &SearchResult) at(index int) !SearchHit {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'search result is uninitialized')
	}
	if index < 0 || index >= r.hits.len {
		return errors.new_literal(err_not_found, .not_found, 'hit index out of bounds')
	}
	return r.hits[index]
}

// hits_view returns a borrowed zero-copy slice of hits valid until destroy().
pub fn (r &SearchResult) hits_view() []SearchHit {
	if !r.initialized {
		return []SearchHit{}
	}
	return r.hits
}

// destroy frees owned hit storage. Strictly idempotent under -gc none.
pub fn (mut r SearchResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		r.hits.free()
	}
	r.hits = []SearchHit{}
	r.matched = 0
	r.evaluated = 0
	r.exact_count = false
	r.rev = 0
	r.initialized = false
}

// IndexStats reports descriptive counts, average length, revision, and memory budget usage.
pub struct IndexStats {
pub:
	doc_count          int
	term_count         int
	tag_count          int
	total_tokens       u64
	avg_doc_len        f64
	revision           u64
	memory_used_bytes  u64
	memory_limit_bytes u64
}

struct QueryNode {
	kind     QueryKind
	left     int
	right    int
	text_off int
	text_len int
	depth    int
}

// Query is a single-owner flat-arena boolean, phrase, and tag query AST.
// Call destroy() idempotently under -gc none.
pub struct Query {
mut:
	nodes       []QueryNode
	text_buf    []u8
	root        int
	initialized bool
}

// term_query constructs a leaf term query bounded by limits (analyzed at search time).
pub fn term_query(raw_term string, limits QueryLimits) !Query {
	return make_leaf_query(.term_q, raw_term, limits)
}

// phrase_query constructs an exact ordered phrase query bounded by limits
// (requires PositionsPolicy.with_positions at search time).
pub fn phrase_query(raw_phrase string, limits QueryLimits) !Query {
	return make_leaf_query(.phrase_q, raw_phrase, limits)
}

// tag_query constructs an exact Roaring bitmap tag-filter query bounded by limits.
pub fn tag_query(tag string, limits QueryLimits) !Query {
	return make_leaf_query(.tag_q, tag, limits)
}

// and_query returns a new owned Query intersecting q and other within limits without mutating operands.
pub fn (q &Query) and_query(other &Query, limits QueryLimits) !Query {
	return combine_queries(q, other, .and_q, limits)
}

// or_query returns a new owned Query uniting q and other within limits without mutating operands.
pub fn (q &Query) or_query(other &Query, limits QueryLimits) !Query {
	return combine_queries(q, other, .or_q, limits)
}

// not_query returns a new owned Query computing set difference (q AND NOT exclude) within limits.
pub fn (q &Query) not_query(exclude &Query, limits QueryLimits) !Query {
	return combine_queries(q, exclude, .not_q, limits)
}

// is_valid reports whether q is initialized and not destroyed.
pub fn (q &Query) is_valid() bool {
	return q.initialized
}

// node_count returns the number of AST nodes in q.
pub fn (q &Query) node_count() int {
	if !q.initialized {
		return 0
	}
	return q.nodes.len
}

// depth returns the maximum nesting depth of q (1 for a leaf query).
pub fn (q &Query) depth() int {
	if !q.initialized || q.nodes.len == 0 {
		return 0
	}
	return q.nodes[q.root].depth
}

// destroy frees owned AST buffers. Strictly idempotent under -gc none.
pub fn (mut q Query) destroy() {
	if !q.initialized {
		return
	}
	unsafe {
		q.nodes.free()
		q.text_buf.free()
	}
	q.nodes = []QueryNode{}
	q.text_buf = []u8{}
	q.root = 0
	q.initialized = false
}

// Snapshot is an isolated point-in-time read copy of a fulltext.Index at a fixed revision.
// Call destroy() idempotently under -gc none.
pub struct Snapshot {
mut:
	data        FullTextData
	rev         u64
	initialized bool
}

// is_valid reports whether s is initialized and not destroyed.
pub fn (s &Snapshot) is_valid() bool {
	return s.initialized
}

// revision returns the captured index revision.
pub fn (s &Snapshot) revision() u64 {
	if !s.initialized {
		return 0
	}
	return s.rev
}

// doc_count returns the number of documents captured in s.
pub fn (s &Snapshot) doc_count() int {
	if !s.initialized {
		return 0
	}
	return s.data.live_doc_count
}

// term_count returns the number of distinct terms captured in s.
pub fn (s &Snapshot) term_count() int {
	if !s.initialized {
		return 0
	}
	return s.data.live_term_count
}

// contains reports whether doc_id existed in s.
pub fn (s &Snapshot) contains(doc_id DocId) bool {
	if !s.initialized || doc_id == 0 {
		return false
	}
	return s.data.live_docs.contains(u32(doc_id))
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the Snapshot's Analyzer.
pub fn (s &Snapshot) analyzer_fingerprint() u64 {
	if !s.initialized {
		return 0
	}
	return s.data.az.fingerprint()
}

// unicode_profile returns the pinned UnicodeProfile of the Snapshot's Analyzer (.unset if uninitialized).
pub fn (s &Snapshot) unicode_profile() ctext.UnicodeProfile {
	if !s.initialized {
		return .unset
	}
	return s.data.az.unicode_profile()
}

// unicode_table_hash returns the 32-byte SHA-256 UCD table digest of the Snapshot's UnicodeProfile.
pub fn (s &Snapshot) unicode_table_hash() ![32]u8 {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	return s.data.az.unicode_table_hash() or { return map_analyzer_err(err) }
}

// verify_analyzer fails closed with err_analyzer_mismatch (110211) if s does not match (cfg, profile).
pub fn (s &Snapshot) verify_analyzer(cfg analyzer.AnalyzerConfig, profile ctext.UnicodeProfile) ! {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	validate_fulltext_profile(profile)!
	expected_fp := cfg.fingerprint_for(profile) or { return map_analyzer_err(err) }
	if s.data.az.unicode_profile() != profile || s.data.az.fingerprint() != expected_fp {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'snapshot analyzer profile or fingerprint mismatch')
	}
}

// search evaluates a structured Query against this immutable Snapshot.
pub fn (s &Snapshot) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	return s.data.search_query_data(ctx, q, opts, s.rev)
}

// search_with_profile verifies expected_profile against the Snapshot's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating q.
pub fn (s &Snapshot) search_with_profile(ctx &bctx.Context, q &Query, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	if s.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'snapshot unicode profile mismatch')
	}
	return s.data.search_query_data(ctx, q, opts, s.rev)
}

// search_text analyzes raw_query with mode and evaluates it against this immutable Snapshot.
pub fn (s &Snapshot) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	return s.data.search_text_data(ctx, raw_query, mode, opts, s.rev)
}

// search_text_with_profile verifies expected_profile against the Snapshot's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating raw_query.
pub fn (s &Snapshot) search_text_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	if s.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'snapshot unicode profile mismatch')
	}
	return s.data.search_text_data(ctx, raw_query, mode, opts, s.rev)
}

fn check_allow_ids(allow_ids &bitset.Bitmap) ! {
	if allow_ids == unsafe { nil } || !allow_ids.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'allow_ids bitmap is uninitialized')
	}
}

// search_text_filtered analyzes raw_query once, combines terms according to mode,
// filters candidates through allow_ids before top-k selection, and returns BM25
// hits. IDF and avgdl use all live documents in the snapshot, not the bitmap.
pub fn (s &Snapshot) search_text_filtered(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	check_allow_ids(allow_ids)!
	return s.data.search_text_filtered_data(ctx, raw_query, mode, allow_ids, opts, s.rev)
}

// search_text_filtered_with_profile verifies expected_profile against the Snapshot's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating filtered raw_query.
pub fn (s &Snapshot) search_text_filtered_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	check_allow_ids(allow_ids)!
	if s.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'snapshot unicode profile mismatch')
	}
	return s.data.search_text_filtered_data(ctx, raw_query, mode, allow_ids, opts, s.rev)
}

// destroy releases all resources owned by s. Strictly idempotent under -gc none.
pub fn (mut s Snapshot) destroy() {
	if !s.initialized {
		return
	}
	free_fulltext_data(mut s.data)
	s.rev = 0
	s.initialized = false
}

// Index is a ref-counted, mutex-protected full-text inverted index backed by Roaring bitmaps.
// Shared closed state and mutex live in shared heap state; close() applies to all clones.
// Use clone_handle() for concurrent threads and call destroy() on every handle.
pub struct Index {
mut:
	state       &FullTextState = unsafe { nil }
	initialized bool
}

// new_index_with_profile validates cfg and profile and constructs an empty fulltext.Index
// pinned to the explicit UnicodeProfile. Fails closed on .unset profile.
pub fn new_index_with_profile(cfg IndexConfig, profile ctext.UnicodeProfile) !Index {
	st := new_fulltext_state_with_profile(cfg, profile)!
	return Index{
		state:       st
		initialized: true
	}
}

// new_index validates cfg and constructs an empty fulltext.Index under the frozen legacy .u16_0 profile.
pub fn new_index(cfg IndexConfig) !Index {
	return new_index_with_profile(cfg, .u16_0)
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &Index) clone_handle() !Index {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	if st.closed {
		st.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	_ = stdatomic.add_i64(&st.refs, 1)
	st.mtx.unlock()
	return Index{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &Index) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

// prepare_add validates doc, runs analysis, checks limits, and reserves delta budget without mutating state.
pub fn (mut idx Index) prepare_add(doc Document) !PreparedDoc {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return prepare_doc_locked(mut st, doc, false)
}

// prepare_upsert validates doc, runs analysis, checks net limits, and reserves delta budget without mutating state.
pub fn (mut idx Index) prepare_upsert(doc Document) !PreparedDoc {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return prepare_doc_locked(mut st, doc, true)
}

// commit_prepared publishes a matching PreparedDoc staged on this Index.
pub fn (mut idx Index) commit_prepared(mut p PreparedDoc) ! {
	if !idx.initialized || idx.state == unsafe { nil } || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index or prepared doc is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	commit_prepared_locked(mut st, mut p)!
}

// abort_prepared discards an uncommitted PreparedDoc and releases its budget reservation.
pub fn (mut idx Index) abort_prepared(mut p PreparedDoc) {
	p.destroy()
}

// add strictly inserts doc, failing atomically with err_duplicate_doc if doc.id exists.
pub fn (mut idx Index) add(doc Document) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	mut p := prepare_doc_locked(mut st, doc, false)!
	defer {
		p.destroy()
	}
	commit_prepared_locked(mut st, mut p)!
}

// upsert inserts or atomically replaces doc, preserving previous postings on error.
pub fn (mut idx Index) upsert(doc Document) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	mut p := prepare_doc_locked(mut st, doc, true)!
	defer {
		p.destroy()
	}
	commit_prepared_locked(mut st, mut p)!
}

// remove deletes doc_id and updates postings/stats, returning RemoveResult{ removed: true } if existed.
pub fn (mut idx Index) remove(doc_id DocId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc_id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.rev == max_u64 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext revision counter exhausted')
	}
	if !st.data.doc_map.contains(u64(doc_id)) {
		return RemoveResult{
			removed: false
		}
	}
	remove_doc_locked(mut st.data, doc_id)
	sync_active_lease_locked(mut st.data, st.data.used_bytes)!
	st.rev++
	return RemoveResult{
		removed: true
	}
}

// contains reports whether doc_id is currently indexed.
pub fn (idx &Index) contains(doc_id DocId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || doc_id == 0 {
		return false
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.live_docs.contains(u32(doc_id))
}

// doc_count returns the count of indexed documents.
pub fn (idx &Index) doc_count() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.live_doc_count
}

// term_count returns the count of distinct live terms.
pub fn (idx &Index) term_count() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.live_term_count
}

// revision returns the monotonic mutation counter.
pub fn (idx &Index) revision() u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.rev
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the index's Analyzer.
pub fn (idx &Index) analyzer_fingerprint() u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.az_fp
}

// unicode_profile returns the pinned UnicodeProfile of the index (.unset if uninitialized).
pub fn (idx &Index) unicode_profile() ctext.UnicodeProfile {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.az.unicode_profile()
}

// unicode_table_hash returns the canonical 32-byte SHA-256 UCD table digest of the index's profile.
pub fn (idx &Index) unicode_table_hash() ![32]u8 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	return st.data.az.unicode_table_hash() or { return map_analyzer_err(err) }
}

// verify_analyzer fails closed with err_analyzer_mismatch (110211) if idx's active
// UnicodeProfile or canonical fingerprint differs from (cfg, profile).
pub fn (idx &Index) verify_analyzer(cfg analyzer.AnalyzerConfig, profile ctext.UnicodeProfile) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_fulltext_profile(profile)!
	expected_fp := cfg.fingerprint_for(profile) or { return map_analyzer_err(err) }
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.data.az.unicode_profile() != profile || st.az_fp != expected_fp {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'index analyzer profile or fingerprint mismatch')
	}
}

// stats returns descriptive index counts, average length, revision, and memory usage.
pub fn (idx &Index) stats() IndexStats {
	if !idx.initialized || idx.state == unsafe { nil } {
		return IndexStats{}
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	d := &st.data
	avg := if d.live_doc_count > 0 { f64(d.total_tokens) / f64(d.live_doc_count) } else { 0.0 }
	return IndexStats{
		doc_count:          d.live_doc_count
		term_count:         d.live_term_count
		tag_count:          d.live_tag_count
		total_tokens:       d.total_tokens
		avg_doc_len:        avg
		revision:           st.rev
		memory_used_bytes:  d.budget.used()
		memory_limit_bytes: d.memory_budget_bytes
	}
}

// posting_bitmap returns an owned Roaring Bitmap clone of DocIds containing raw_term.
pub fn (idx &Index) posting_bitmap(raw_term string) !bitset.Bitmap {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_utf8_str(raw_term)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	mut ts := st.data.az.analyze(raw_term) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: st.data.max_containers
		})
	}
	t0 := st.data.find_term_index_bytes(ts.term_bytes(0)!)
	if t0 < 0 {
		return bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: st.data.max_containers
		})
	}
	mut bm := clone_bitmap(&st.data.terms[t0].doc_bitmap, st.data.max_containers)!
	for i := 1; i < ts.len(); i++ {
		ti := st.data.find_term_index_bytes(ts.term_bytes(i)!)
		if ti < 0 {
			bm.destroy()
			return bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: st.data.max_containers
			})
		}
		bitmap_intersect_mut(mut bm, &st.data.terms[ti].doc_bitmap) or {
			bm.destroy()
			return err
		}
	}
	return bm
}

// tag_bitmap returns an owned Roaring Bitmap clone of DocIds tagged with exact tag.
pub fn (idx &Index) tag_bitmap(tag string) !bitset.Bitmap {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_utf8_str(tag)!
	if tag == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'tag must not be empty')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	tb := unsafe { tag.str.vbytes(tag.len) }
	t_idx := st.data.find_tag_index_bytes(tb)
	if t_idx < 0 {
		return bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: st.data.max_containers
		})
	}
	return clone_bitmap(&st.data.tags[t_idx].doc_bitmap, st.data.max_containers)
}

// search evaluates a structured Query and returns ranked BM25 SearchHits.
pub fn (idx &Index) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	return st.data.search_query_data(ctx, q, opts, st.rev)
}

// search_with_profile verifies expected_profile against the index's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating q.
pub fn (idx &Index) search_with_profile(ctx &bctx.Context, q &Query, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'index unicode profile mismatch')
	}
	return st.data.search_query_data(ctx, q, opts, st.rev)
}

// search_text analyzes raw_query, combines terms according to mode, and returns BM25 hits.
pub fn (idx &Index) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	return st.data.search_text_data(ctx, raw_query, mode, opts, st.rev)
}

// search_text_with_profile verifies expected_profile against the index's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating raw_query.
pub fn (idx &Index) search_text_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'index unicode profile mismatch')
	}
	return st.data.search_text_data(ctx, raw_query, mode, opts, st.rev)
}

// search_text_filtered analyzes raw_query once, combines terms according to mode,
// filters candidates through allow_ids before top-k selection, and returns BM25
// hits. IDF and avgdl use the entire live index, not the bitmap.
pub fn (idx &Index) search_text_filtered(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	check_allow_ids(allow_ids)!
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	return st.data.search_text_filtered_data(ctx, raw_query, mode, allow_ids, opts, st.rev)
}

// search_text_filtered_with_profile verifies expected_profile against the index's UnicodeProfile
// (failing closed with err_analyzer_mismatch on divergence) before evaluating filtered raw_query.
pub fn (idx &Index) search_text_filtered_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	validate_fulltext_profile(expected_profile)!
	check_allow_ids(allow_ids)!
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.data.az.unicode_profile() != expected_profile {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'index unicode profile mismatch')
	}
	return st.data.search_text_filtered_data(ctx, raw_query, mode, allow_ids, opts, st.rev)
}

// snapshot captures an isolated immutable Snapshot of the current index revision.
pub fn (idx &Index) snapshot() !Snapshot {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	snap_data := clone_fulltext_data(&st.data, st.owned_az_cfg)!
	return Snapshot{
		data:        snap_data
		rev:         st.rev
		initialized: true
	}
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx Index) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	st.closed = true
	st.mtx.unlock()
}

// destroy releases this handle's reference and underlying index state on final release.
pub fn (mut idx Index) destroy() {
	if !idx.initialized || idx.state == unsafe { nil } {
		return
	}
	mut st := idx.state
	idx.state = unsafe { nil }
	idx.initialized = false
	rem := stdatomic.sub_i64(&st.refs, 1)
	if rem != 0 {
		return
	}
	free_fulltext_state(mut st)
}
