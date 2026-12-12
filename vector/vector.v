// Module vector provides explicit vector distance metrics with zero-norm handling,
// exact brute-force k-NN reference oracle (FlatIndex), thread-safe approximate HNSW
// graph indexing (HnswIndex) with Roaring bitmap filtering and tombstone compaction,
// retrieval quality metrics (recall_at_k, precision_at_k), and storage.Store persistence.
// Layer 0: zero internal search.* imports.
module vector

import base.context as bctx
import base.errors
import codec
import collections.bitset
import kernels
import kernels.random
import math
import storage
import storage.pages

// Fixed binary framing constants for FlatIndex (SVFL) and HnswIndex (SHNS).
pub const flat_magic = [u8(`S`), `V`, `F`, `L`]!
pub const hnsw_magic = [u8(`S`), `H`, `N`, `S`]!
pub const vector_format_version = u16(1)

// Local stable error codes for module search.vector (110300..110399).
pub const err_invalid_config = 110301
pub const err_uninitialized = 110302
pub const err_closed = 110303
pub const err_invalid_id = 110304
pub const err_duplicate_id = 110305
pub const err_not_found = 110306
pub const err_dim_mismatch = 110307
pub const err_nan_or_inf = 110308
pub const err_zero_norm = 110309
pub const err_limit_exceeded = 110310
pub const err_invalid_options = 110311
pub const err_corrupt = 110312
pub const err_canceled = 110313
pub const err_deadline_exceeded = 110314
pub const err_invalid_context = 110315
pub const err_storage_failed = 110316

// RemoveResult reports whether a remove() call deleted an existing entry.
// Returning a struct rather than !bool avoids V 0.5.3 -gc none narrow-scalar memdup leaks.
pub struct RemoveResult {
pub:
	removed bool
}

// PreparedVector holds a pre-validated, budget-reserved add/upsert staged for atomic commit.
// Call destroy() idempotently if not committed.
pub struct PreparedVector {
mut:
	id          VectorId
	is_upsert   bool
	index_id    u64
	expected_rv u64
	initialized bool
}

// is_valid reports whether p holds a live uncommitted staged vector write.
pub fn (p &PreparedVector) is_valid() bool {
	return p.initialized
}

// destroy releases any uncommitted staged memory/budget reservation idempotently.
pub fn (mut p PreparedVector) destroy() {
	if !p.initialized {
		return
	}
	p.id = 0
	p.index_id = 0
	p.expected_rv = 0
	p.initialized = false
}

// VectorId identifies a vector in FlatIndex, HnswIndex, and QuantizedIndex.
// Zero (0) is reserved and rejected fail-closed.
pub type VectorId = u32

// MetricKind selects the distance metric (uniform convention: smaller is closer).
// Zero value .unset fails closed.
pub enum MetricKind {
	unset
	l2_squared
	l2
	cosine
	dot_product
}

// ZeroNormPolicy specifies how zero L2-norm vectors are handled under cosine or L2 normalization.
// Zero value .unset fails closed.
pub enum ZeroNormPolicy {
	unset
	reject
	max_distance
}

// NormalizeInputPolicy selects whether input vectors are stored/queried raw or L2-normalized.
// Zero value .unset fails closed.
pub enum NormalizeInputPolicy {
	unset
	raw
	l2_normalize
}

// TieBreakPolicy declares total ordering when two neighbors have identical distances.
// Zero value .unset fails closed.
pub enum TieBreakPolicy {
	unset
	id_asc
	id_desc
}

// NeighborSelectPolicy selects simple vs diversity-heuristic neighbor pruning in HNSW.
// Zero value .unset fails closed.
pub enum NeighborSelectPolicy {
	unset
	simple
	heuristic
}

// Metric binds distance kind, floating-point evaluation mode, and zero-norm policy.
pub struct Metric {
pub:
	kind      MetricKind
	fp_mode   kernels.FpMode
	zero_norm ZeroNormPolicy
}

// validate checks that all Metric policy enums are explicitly configured and consistent.
// ZeroNormPolicy.max_distance is valid only for MetricKind.cosine.
pub fn (m Metric) validate() ! {
	if m.kind == .unset || m.fp_mode == .unset || m.zero_norm == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'metric policy enum is unset')
	}
	if m.zero_norm == .max_distance && m.kind != .cosine {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm max_distance is valid only for cosine metric')
	}
}

// distance computes the distance between a and b (smaller is closer), rejecting
// empty/mismatched slices, non-finite elements, and disallowed zero-norm inputs.
pub fn (m Metric) distance(a []f64, b []f64) !f64 {
	m.validate()!
	if a.len == 0 || a.len != b.len {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimensions must be non-empty and equal')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// normalize_into L2-normalizes src into dst without mutating dst on error, returning
// the original L2 norm.
pub fn normalize_into(src []f64, mut dst []f64, zero_norm ZeroNormPolicy) !f64 {
	if zero_norm == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm policy is unset')
	}
	if src.len == 0 || src.len != dst.len {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'normalize_into dimension mismatch')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// Neighbor represents one retrieved vector ID and its distance to the query.
pub struct Neighbor {
pub:
	id       VectorId
	distance f64
}

// compare_neighbors defines a checked deterministic total order (-1, 0, 1) with smaller
// distance first, -0.0 == +0.0 treated as a tie, and declared TieBreakPolicy on equal distance.
// Rejects .unset tie_break and NaN distances fail-closed.
pub fn compare_neighbors(a Neighbor, b Neighbor, tie_break TieBreakPolicy) !int {
	if tie_break == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'tie_break policy is unset')
	}
	if math.is_nan(a.distance) || math.is_nan(b.distance) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'cannot compare NaN neighbor distances')
	}
	if a.distance < b.distance {
		return -1
	}
	if a.distance > b.distance {
		return 1
	}
	if a.id == b.id {
		return 0
	}
	return match tie_break {
		.id_asc {
			if a.id < b.id { -1 } else { 1 }
		}
		.id_desc {
			if a.id > b.id { -1 } else { 1 }
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'tie_break policy is unset')
		}
	}
}

// SearchResult owns the sorted top-k neighbors returned by nearest / nearest_filtered.
// Call destroy() idempotently under -gc none.
pub struct SearchResult {
mut:
	neighbors   []Neighbor
	visited     int
	initialized bool
}

// new_search_result validates neighbors and visited count and constructs an owned SearchResult
// by deep-copying neighbors (caller retains ownership of the input slice).
pub fn new_search_result(neighbors []Neighbor, visited int) !SearchResult {
	if visited < 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'visited count must be >= 0')
	}
	for n in neighbors {
		if n.id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'neighbor id must be non-zero')
		}
		if math.is_nan(n.distance) || math.is_inf(n.distance, 0) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'neighbor distance must be finite')
		}
	}
	mut owned := []Neighbor{len: neighbors.len, cap: neighbors.len}
	for i in 0 .. neighbors.len {
		owned[i] = neighbors[i]
	}
	return SearchResult{
		neighbors:   owned
		visited:     visited
		initialized: true
	}
}

// is_valid reports whether r was initialized and not destroyed.
pub fn (r &SearchResult) is_valid() bool {
	return r.initialized
}

// len returns the number of neighbors in r (0 if uninitialized).
pub fn (r &SearchResult) len() int {
	if !r.initialized {
		return 0
	}
	return r.neighbors.len
}

// visited_nodes returns the number of nodes/vectors evaluated during search.
pub fn (r &SearchResult) visited_nodes() int {
	if !r.initialized {
		return 0
	}
	return r.visited
}

// at returns the neighbor at index, failing with err_not_found if out of range.
pub fn (r &SearchResult) at(index int) !Neighbor {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'search result is uninitialized')
	}
	if index < 0 || index >= r.neighbors.len {
		return errors.new_literal(err_not_found, .not_found, 'neighbor index out of bounds')
	}
	return r.neighbors[index]
}

// neighbors_view returns a borrowed zero-copy slice of sorted neighbors valid until destroy().
pub fn (r &SearchResult) neighbors_view() []Neighbor {
	if !r.initialized {
		return []Neighbor{}
	}
	return r.neighbors
}

// destroy frees owned neighbor storage. Strictly idempotent under -gc none.
pub fn (mut r SearchResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		r.neighbors.free()
	}
	r.neighbors = []Neighbor{}
	r.visited = 0
	r.initialized = false
}

// HnswSearchOptions configures query-time beam width for HnswIndex search.
pub struct HnswSearchOptions {
pub:
	ef_search int
}

// validate checks that ef_search is strictly positive.
pub fn (o HnswSearchOptions) validate() ! {
	if o.ef_search < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'ef_search must be >= 1')
	}
}

// FlatConfig configures an exact brute-force FlatIndex. Zero value fails closed.
pub struct FlatConfig {
pub:
	dim                 int
	metric              MetricKind
	fp_mode             kernels.FpMode
	normalize           NormalizeInputPolicy
	zero_norm           ZeroNormPolicy
	tie_break           TieBreakPolicy
	max_vectors         int
	max_containers      int
	memory_budget_bytes u64
	checksum            codec.ChecksumPolicy
}

// validate checks every FlatConfig policy, checksum requirement (.crc32c), and overflow-safe
// allocation bounds without mutating state.
pub fn (c FlatConfig) validate() ! {
	if c.metric == .unset || c.fp_mode == .unset || c.normalize == .unset
		|| c.zero_norm == .unset || c.tie_break == .unset || c.checksum == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'flat index policy enum is unset')
	}
	if c.checksum != .crc32c {
		return errors.new_literal(err_invalid_config, .invalid_input, 'flat index requires crc32c checksum policy')
	}
	if c.zero_norm == .max_distance && c.metric != .cosine {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm max_distance is valid only for cosine metric')
	}
	if c.dim < 1 || c.max_vectors < 1 || c.max_containers < 1 || c.max_containers > 65536
		|| c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'flat index bounds out of range')
	}
	max_elems := u64(max_int) / 8
	if u64(c.max_vectors) > max_elems / u64(c.dim) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'flat index slab size overflows int')
	}
}

// FlatStats reports descriptive live counts and memory budget accounting for FlatIndex.
pub struct FlatStats {
pub:
	live_count         int
	dim                int
	memory_used_bytes  u64
	memory_limit_bytes u64
}

// FlatIndex is a single-owner exact brute-force nearest-neighbor reference index.
// Call destroy() idempotently under -gc none.
pub struct FlatIndex {
mut:
	cfg         FlatConfig
	closed      bool
	initialized bool
}

// new_flat_index validates cfg and constructs an empty exact FlatIndex.
pub fn new_flat_index(cfg FlatConfig) !FlatIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &FlatIndex) is_valid() bool {
	return idx.initialized
}

// add strictly inserts a new vector under id, rejecting duplicates atomically.
pub fn (mut idx FlatIndex) add(id VectorId, vec []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// upsert inserts or atomically replaces the vector stored under id.
pub fn (mut idx FlatIndex) upsert(id VectorId, vec []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// prepare_add validates id/vec, capacity, and reserves memory budget without mutating live state.
pub fn (mut idx FlatIndex) prepare_add(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// prepare_upsert validates id/vec and reserves any delta memory budget without mutating live state.
pub fn (mut idx FlatIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// commit_prepared publishes a matching PreparedVector staged on this FlatIndex.
pub fn (mut idx FlatIndex) commit_prepared(mut p PreparedVector) ! {
	if !idx.initialized || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index or prepared write is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// abort_prepared discards an uncommitted PreparedVector and releases its budget reservation.
pub fn (mut idx FlatIndex) abort_prepared(mut p PreparedVector) {
	p.destroy()
}

// remove deletes id if present, returning RemoveResult{ removed: true } when deleted.
pub fn (mut idx FlatIndex) remove(id VectorId) !RemoveResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// contains reports whether id is currently indexed.
pub fn (idx &FlatIndex) contains(id VectorId) bool {
	if !idx.initialized || idx.closed || id == 0 {
		return false
	}
	return false
}

// get_vector_into copies the stored vector for id into dst without reallocating.
pub fn (idx &FlatIndex) get_vector_into(id VectorId, mut dst []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// len returns the number of live vectors (0 if uninitialized).
pub fn (idx &FlatIndex) len() int {
	return 0
}

// dim returns the fixed vector dimension (0 if uninitialized).
pub fn (idx &FlatIndex) dim() int {
	if !idx.initialized {
		return 0
	}
	return idx.cfg.dim
}

// stats returns descriptive counters and memory budget usage.
pub fn (idx &FlatIndex) stats() FlatStats {
	return FlatStats{}
}

// nearest returns the exact top-k nearest neighbors to query.
pub fn (idx &FlatIndex) nearest(ctx &bctx.Context, query []f64, k int) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// nearest_filtered returns the exact top-k nearest neighbors whose IDs belong to allow_ids.
pub fn (idx &FlatIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// nearest_into writes up to dst.len exact nearest neighbors into dst and returns count written.
pub fn (idx &FlatIndex) nearest_into(ctx &bctx.Context, query []f64, mut dst []Neighbor) !int {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// encode_bytes serializes idx as a CRC32C-framed SVFL binary snapshot (caller owns returned []u8).
pub fn (idx &FlatIndex) encode_bytes() ![]u8 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// decode_flat_bytes validates and decodes an SVFL snapshot against cfg.
pub fn decode_flat_bytes(raw []u8, cfg FlatConfig) !FlatIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// save_to_store persists idx to st under key at the specified durability tier, returning commit_ts.
pub fn (idx &FlatIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// load_flat_from_store reads and validates an SVFL snapshot from st under key.
pub fn load_flat_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg FlatConfig) !FlatIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// close marks idx closed; repeated calls are idempotent.
pub fn (mut idx FlatIndex) close() ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	idx.closed = true
}

// destroy releases all resources owned by idx. Strictly idempotent under -gc none.
pub fn (mut idx FlatIndex) destroy() {
	if !idx.initialized {
		return
	}
	idx.closed = true
	idx.initialized = false
}

// HnswConfig configures a thread-safe HNSW approximate nearest-neighbor index.
// Zero value fails closed. max_slots >= max_vectors explicitly bounds physical graph slots
// (live + tombstoned nodes prior to compact()).
pub struct HnswConfig {
pub:
	dim                 int
	metric              MetricKind
	fp_mode             kernels.FpMode
	normalize           NormalizeInputPolicy
	zero_norm           ZeroNormPolicy
	tie_break           TieBreakPolicy
	neighbor_select     NeighborSelectPolicy
	m                   int
	ef_construction     int
	max_levels          int
	max_vectors         int
	max_slots           int
	max_containers      int
	memory_budget_bytes u64
	seed                random.Seed
	rng_algo            random.Algorithm
	checksum            codec.ChecksumPolicy
}

// validate checks every HnswConfig policy, checksum requirement (.crc32c), graph bound,
// RNG algorithm, and overflow-safe slab sizing.
pub fn (c HnswConfig) validate() ! {
	if c.metric == .unset || c.fp_mode == .unset || c.normalize == .unset
		|| c.zero_norm == .unset || c.tie_break == .unset || c.neighbor_select == .unset
		|| c.rng_algo == .unset || c.checksum == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw policy enum is unset')
	}
	if c.checksum != .crc32c {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw index requires crc32c checksum policy')
	}
	if c.zero_norm == .max_distance && c.metric != .cosine {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm max_distance is valid only for cosine metric')
	}
	if c.dim < 1 || c.m < 2 || c.ef_construction < c.m || c.max_levels < 1 || c.max_levels > 32
		|| c.max_vectors < 1 || c.max_slots < c.max_vectors || c.max_containers < 1
		|| c.max_containers > 65536 || c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw bounds out of range')
	}
	max_elems := u64(max_int) / 8
	if u64(c.max_slots) > max_elems / u64(c.dim) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw vector slab size overflows int')
	}
}

// HnswStats reports live vectors, tombstones, graph levels, and memory budget usage.
pub struct HnswStats {
pub:
	live_count         int
	tombstone_count    int
	total_slots        int
	max_level          int
	dim                int
	memory_used_bytes  u64
	memory_limit_bytes u64
}

// HnswIndex is a ref-counted, mutex-protected HNSW approximate nearest-neighbor index.
// Shared closed state and mutex live in shared heap state; close() applies to all clones.
// Use clone_handle() for concurrent worker threads and call destroy() on each handle.
pub struct HnswIndex {
mut:
	cfg         HnswConfig
	initialized bool
}

// new_hnsw_index validates cfg and constructs an empty HnswIndex.
pub fn new_hnsw_index(cfg HnswConfig) !HnswIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &HnswIndex) clone_handle() !HnswIndex {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &HnswIndex) is_valid() bool {
	return idx.initialized
}

// prepare_add validates id/vec, capacity, physical slots, and reserves memory budget without mutating state.
pub fn (mut idx HnswIndex) prepare_add(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// prepare_upsert validates id/vec, slot capacity, and reserves delta budget without mutating state.
pub fn (mut idx HnswIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// commit_prepared publishes a matching PreparedVector staged on this HnswIndex.
pub fn (mut idx HnswIndex) commit_prepared(mut p PreparedVector) ! {
	if !idx.initialized || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index or prepared write is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// abort_prepared discards an uncommitted PreparedVector and releases its budget reservation.
pub fn (mut idx HnswIndex) abort_prepared(mut p PreparedVector) {
	p.destroy()
}

// add strictly inserts a new live vector under id, rejecting duplicate live IDs atomically.
pub fn (mut idx HnswIndex) add(id VectorId, vec []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// upsert inserts or atomically replaces id (tombstoning the old physical slot on replacement).
pub fn (mut idx HnswIndex) upsert(id VectorId, vec []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// remove tombstones id's physical slot while preserving routing bridges, returning RemoveResult.
pub fn (mut idx HnswIndex) remove(id VectorId) !RemoveResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// compact rebuilds the HNSW graph over live vectors only, reclaiming tombstoned slots and memory
// budget leases, and returns the count of tombstones reclaimed.
pub fn (mut idx HnswIndex) compact(ctx &bctx.Context) !int {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// contains reports whether id is currently live (not absent or tombstoned).
pub fn (idx &HnswIndex) contains(id VectorId) bool {
	if !idx.initialized || id == 0 {
		return false
	}
	return false
}

// get_vector_into copies the stored vector for live id into dst without reallocating.
pub fn (idx &HnswIndex) get_vector_into(id VectorId, mut dst []f64) ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// len returns the count of live (non-tombstoned) vectors.
pub fn (idx &HnswIndex) len() int {
	return 0
}

// tombstone_count returns the count of currently tombstoned slots pending compact().
pub fn (idx &HnswIndex) tombstone_count() int {
	return 0
}

// dim returns the fixed vector dimension.
pub fn (idx &HnswIndex) dim() int {
	if !idx.initialized {
		return 0
	}
	return idx.cfg.dim
}

// stats returns descriptive HNSW graph and budget counters.
pub fn (idx &HnswIndex) stats() HnswStats {
	return HnswStats{}
}

// nearest performs approximate top-k HNSW search requiring opts.ef_search >= k.
pub fn (idx &HnswIndex) nearest(ctx &bctx.Context, query []f64, k int, opts HnswSearchOptions) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// nearest_filtered performs filtered approximate top-k HNSW search strictly restricted to allow_ids.
pub fn (idx &HnswIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, opts HnswSearchOptions) !SearchResult {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// encode_bytes serializes idx as a CRC32C-framed SHNS snapshot (caller owns returned []u8).
pub fn (idx &HnswIndex) encode_bytes() ![]u8 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// decode_hnsw_bytes validates and decodes an SHNS snapshot against cfg.
pub fn decode_hnsw_bytes(raw []u8, cfg HnswConfig) !HnswIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// save_to_store persists idx to st under key at durability, returning commit_ts.
pub fn (idx &HnswIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// load_hnsw_from_store loads and validates an SHNS snapshot from st under key.
pub fn load_hnsw_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HnswConfig) !HnswIndex {
	cfg.validate()!
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// close marks the shared HNSW index state closed across all cloned handles; idempotent.
pub fn (mut idx HnswIndex) close() ! {
	if !idx.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx HnswIndex) destroy() {
	if !idx.initialized {
		return
	}
	idx.initialized = false
}

// recall_at_k computes |approx[..min(k,len)] ∩ exact[..min(k,len)]| / min(k, exact.len).
// Fails closed on k <= 0 or duplicate IDs within either prefix.
pub fn recall_at_k(approx []Neighbor, exact []Neighbor, k int) !f64 {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	_ = math.is_nan(0.0)
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}

// precision_at_k computes |approx[..min(k,len)] ∩ exact[..min(k,len)]| / k.
// Fails closed on k <= 0 or duplicate IDs within either prefix.
pub fn precision_at_k(approx []Neighbor, exact []Neighbor, k int) !f64 {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	return errors.new_literal(err_uninitialized, .unsupported, 'not implemented')
}
