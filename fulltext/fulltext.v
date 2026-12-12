// Module fulltext implements the V6 `search` surface: a thread-safe inverted index
// backed by Roaring collections.bitset.Bitmap postings and tag filters, composable
// boolean/phrase/tag queries, deterministic Okapi BM25 ranking with explicit IDF and
// tie-break policies, isolated point-in-time Snapshots, memory budgets, and SFTS
// CRC32C persistence via storage.Store.
// Layer 1: imports search.analyzer only within search.*.
module fulltext

import base.context as bctx
import base.errors
import codec
import collections.bitset
import collections.hash
import math
import search.analyzer
import storage
import storage.pages

// Fixed binary framing constants for SFTS snapshots.
pub const fulltext_magic = [u8(`S`), `F`, `T`, `S`]!
pub const fulltext_format_version = u16(1)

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

// PreparedDoc holds an analyzed, pre-validated, budget-reserved add/upsert staged for atomic commit.
// Call destroy() idempotently if not committed.
pub struct PreparedDoc {
mut:
	doc_id      DocId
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
	p.doc_id = 0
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
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// score_term computes the exact Okapi BM25 contribution of one term in one document.
pub fn (r Ranker) score_term(term_freq int, doc_len int, avg_doc_len f64, doc_freq int, total_docs int) !f64 {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ranker is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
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
	c.analyzer.validate()!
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

// SearchOptions configures top-k cap and explicit score threshold policy.
// Zero value fails closed because threshold == .unset.
pub struct SearchOptions {
pub:
	top_k     int
	threshold ScoreThresholdMode
	min_score f64
}

// validate checks top_k >= 1, explicit threshold mode, and consistent min_score.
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

// total_matched returns the total number of documents matching the query before top_k truncation.
pub fn (r &SearchResult) total_matched() int {
	if !r.initialized {
		return 0
	}
	return r.matched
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
	limits.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// phrase_query constructs an exact ordered phrase query bounded by limits
// (requires PositionsPolicy.with_positions at search time).
pub fn phrase_query(raw_phrase string, limits QueryLimits) !Query {
	limits.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// tag_query constructs an exact Roaring bitmap tag-filter query bounded by limits.
pub fn tag_query(tag string, limits QueryLimits) !Query {
	limits.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// and_query returns a new owned Query intersecting q and other within limits without mutating operands.
pub fn (q &Query) and_query(other &Query, limits QueryLimits) !Query {
	limits.validate()!
	if !q.initialized || !other.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// or_query returns a new owned Query uniting q and other within limits without mutating operands.
pub fn (q &Query) or_query(other &Query, limits QueryLimits) !Query {
	limits.validate()!
	if !q.initialized || !other.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// not_query returns a new owned Query computing set difference (q AND NOT exclude) within limits.
pub fn (q &Query) not_query(exclude &Query, limits QueryLimits) !Query {
	limits.validate()!
	if !q.initialized || !exclude.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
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
	return 0
}

// term_count returns the number of distinct terms captured in s.
pub fn (s &Snapshot) term_count() int {
	return 0
}

// contains reports whether doc_id existed in s.
pub fn (s &Snapshot) contains(doc_id DocId) bool {
	return false
}

// search evaluates a structured Query against this immutable Snapshot.
pub fn (s &Snapshot) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// search_text analyzes raw_query with mode and evaluates it against this immutable Snapshot.
pub fn (s &Snapshot) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'snapshot is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// destroy releases all resources owned by s. Strictly idempotent under -gc none.
pub fn (mut s Snapshot) destroy() {
	if !s.initialized {
		return
	}
	s.rev = 0
	s.initialized = false
}

// Index is a ref-counted, mutex-protected full-text inverted index backed by Roaring bitmaps.
// Shared closed state and mutex live in shared heap state; close() applies to all clones.
// Use clone_handle() for concurrent threads and call destroy() on every handle.
pub struct Index {
mut:
	initialized bool
}

// new_index validates cfg and constructs an empty fulltext.Index.
pub fn new_index(cfg IndexConfig) !Index {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &Index) clone_handle() !Index {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &Index) is_valid() bool {
	return idx.initialized
}

// prepare_add validates doc, runs analysis, checks limits, and reserves delta budget without mutating state.
pub fn (mut idx Index) prepare_add(doc Document) !PreparedDoc {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// prepare_upsert validates doc, runs analysis, checks net limits, and reserves delta budget without mutating state.
pub fn (mut idx Index) prepare_upsert(doc Document) !PreparedDoc {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// commit_prepared publishes a matching PreparedDoc staged on this Index.
pub fn (mut idx Index) commit_prepared(mut p PreparedDoc) ! {
	if !idx.initialized || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index or prepared doc is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// abort_prepared discards an uncommitted PreparedDoc and releases its budget reservation.
pub fn (mut idx Index) abort_prepared(mut p PreparedDoc) {
	p.destroy()
}

// add strictly inserts doc, failing atomically with err_duplicate_doc if doc.id exists.
pub fn (mut idx Index) add(doc Document) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// upsert inserts or atomically replaces doc, preserving previous postings on error.
pub fn (mut idx Index) upsert(doc Document) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// remove deletes doc_id and updates postings/stats, returning RemoveResult{ removed: true } if existed.
pub fn (mut idx Index) remove(doc_id DocId) !RemoveResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	if doc_id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'doc_id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// contains reports whether doc_id is currently indexed.
pub fn (idx &Index) contains(doc_id DocId) bool {
	return false
}

// doc_count returns the count of indexed documents.
pub fn (idx &Index) doc_count() int {
	return 0
}

// term_count returns the count of distinct live terms.
pub fn (idx &Index) term_count() int {
	return 0
}

// revision returns the monotonic mutation counter.
pub fn (idx &Index) revision() u64 {
	return 0
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the index's Analyzer.
pub fn (idx &Index) analyzer_fingerprint() u64 {
	return 0
}

// stats returns descriptive index counts, average length, revision, and memory usage.
pub fn (idx &Index) stats() IndexStats {
	return IndexStats{}
}

// posting_bitmap returns an owned Roaring Bitmap clone of DocIds containing raw_term.
pub fn (idx &Index) posting_bitmap(raw_term string) !bitset.Bitmap {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// tag_bitmap returns an owned Roaring Bitmap clone of DocIds tagged with exact tag.
pub fn (idx &Index) tag_bitmap(tag string) !bitset.Bitmap {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// search evaluates a structured Query and returns ranked BM25 SearchHits.
pub fn (idx &Index) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// search_text analyzes raw_query, combines terms according to mode, and returns BM25 hits.
pub fn (idx &Index) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// snapshot captures an isolated immutable Snapshot of the current index revision.
pub fn (idx &Index) snapshot() !Snapshot {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// encode_bytes serializes idx as a CRC32C-framed SFTS payload (caller owns returned []u8).
pub fn (idx &Index) encode_bytes() ![]u8 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// decode_bytes validates SFTS framing, checksum, and analyzer fingerprint parity against cfg.
pub fn decode_bytes(raw []u8, cfg IndexConfig) !Index {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// save_to_store persists idx into st under key at durability, returning commit_ts.
pub fn (idx &Index) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// load_from_store loads and validates an SFTS snapshot from st under key against cfg.
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg IndexConfig) !Index {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx Index) close() ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
}

// destroy releases this handle's reference and underlying index state on final release.
pub fn (mut idx Index) destroy() {
	if !idx.initialized {
		return
	}
	idx.initialized = false
}
