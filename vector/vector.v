// Module vector provides explicit vector distance metrics with zero-norm handling,
// exact brute-force k-NN reference oracle (FlatIndex), thread-safe approximate HNSW
// graph indexing (HnswIndex) with Roaring bitmap filtering and tombstone compaction,
// retrieval quality metrics (recall_at_k, precision_at_k), and storage.Store persistence.
// Layer 0: zero internal search.* imports.
module vector

import base.context as bctx
import base.errors
import base.resources
import codec
import collections.bitset
import collections.hash
import kernels
import kernels.numeric
import kernels.random
import math
import storage
import storage.pages
import sync
import sync.stdatomic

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
	vec         []f64
	hnsw_norm   f64
	lease       resources.Lease
	has_lease   bool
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
	if p.has_lease {
		p.lease.close()
		p.has_lease = false
	}
	if p.vec.cap > 0 {
		unsafe { p.vec.free() }
	}
	p.vec = []f64{}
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

fn map_numeric_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == numeric.err_nan_or_inf {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
	}
	if code == numeric.err_length_mismatch {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimension mismatch')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'invalid numeric policy')
}

fn map_kernels_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == kernels.err_nan_or_inf {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
	}
	if code == kernels.err_length_mismatch {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimension mismatch')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'invalid kernel policy')
}

// distance computes the distance between a and b (smaller is closer), rejecting
// empty/mismatched slices, non-finite elements, and disallowed zero-norm inputs.
pub fn (m Metric) distance(a []f64, b []f64) !f64 {
	m.validate()!
	if a.len == 0 || a.len != b.len {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimensions must be non-empty and equal')
	}
	match m.kind {
		.l2_squared {
			if m.fp_mode == .strict {
				mut acc := numeric.new_accumulator(.reject) or { return map_numeric_err(err) }
				for i in 0 .. a.len {
					if !math.is_finite(a[i]) || !math.is_finite(b[i]) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
					}
					d := a[i] - b[i]
					sq := d * d
					if !math.is_finite(sq) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2_squared term')
					}
					acc.add(sq) or { return map_numeric_err(err) }
				}
				res := acc.sum() or { return map_numeric_err(err) }
				if !math.is_finite(res) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2_squared distance')
				}
				return res
			}
			mut s0 := 0.0
			mut s1 := 0.0
			mut s2 := 0.0
			mut s3 := 0.0
			mut i := 0
			for a.len - i >= 4 {
				if !math.is_finite(a[i]) || !math.is_finite(b[i])
					|| !math.is_finite(a[i + 1]) || !math.is_finite(b[i + 1])
					|| !math.is_finite(a[i + 2]) || !math.is_finite(b[i + 2])
					|| !math.is_finite(a[i + 3]) || !math.is_finite(b[i + 3]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
				}
				d0 := a[i] - b[i]
				d1 := a[i + 1] - b[i + 1]
				d2 := a[i + 2] - b[i + 2]
				d3 := a[i + 3] - b[i + 3]
				s0 += d0 * d0
				s1 += d1 * d1
				s2 += d2 * d2
				s3 += d3 * d3
				i += 4
			}
			for i < a.len {
				if !math.is_finite(a[i]) || !math.is_finite(b[i]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
				}
				d := a[i] - b[i]
				s0 += d * d
				i++
			}
			res := (s0 + s1) + (s2 + s3)
			if !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2_squared distance')
			}
			return res
		}
		.l2 {
			mut scale := 0.0
			mut ssq := 1.0
			for i in 0 .. a.len {
				if !math.is_finite(a[i]) || !math.is_finite(b[i]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
				}
				abs_x := math.abs(a[i] - b[i])
				if !math.is_finite(abs_x) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2 difference')
				}
				if abs_x != 0.0 {
					if scale < abs_x {
						r := scale / abs_x
						ssq = 1.0 + ssq * r * r
						scale = abs_x
					} else {
						r := abs_x / scale
						ssq += r * r
					}
				}
			}
			if scale == 0.0 {
				return 0.0
			}
			res := scale * math.sqrt(ssq)
			if !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2 distance')
			}
			return res
		}
		.cosine {
			na := numeric.norm_l2(a, .reject) or { return map_numeric_err(err) }
			nb := numeric.norm_l2(b, .reject) or { return map_numeric_err(err) }
			if na == 0.0 || nb == 0.0 {
				if m.zero_norm == .reject {
					return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector in cosine metric')
				}
				return 2.0
			}
			dot := if m.fp_mode == .strict {
				numeric.dot_compensated(a, b, .reject) or { return map_numeric_err(err) }
			} else {
				kernels.dot_f64(a, b, .approx, .reject) or { return map_kernels_err(err) }
			}
			mut cos_sim := (dot / na) / nb
			if !math.is_finite(cos_sim) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite cosine similarity')
			}
			if cos_sim > 1.0 {
				cos_sim = 1.0
			} else if cos_sim < -1.0 {
				cos_sim = -1.0
			}
			mut dist := 1.0 - cos_sim
			if dist < 0.0 {
				dist = 0.0
			} else if dist > 2.0 {
				dist = 2.0
			}
			return dist
		}
		.dot_product {
			dot := if m.fp_mode == .strict {
				numeric.dot_compensated(a, b, .reject) or { return map_numeric_err(err) }
			} else {
				kernels.dot_f64(a, b, .approx, .reject) or { return map_kernels_err(err) }
			}
			res := -dot
			if !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product distance')
			}
			return res
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'metric kind is unset')
		}
	}
}

// Both inputs have already passed validate_vec or snapshot validation.
@[inline]
fn l2_squared_approx_validated(a []f64, b []f64) !f64 {
	mut s0 := 0.0
	mut s1 := 0.0
	mut s2 := 0.0
	mut s3 := 0.0
	mut i := 0
	for a.len - i >= 4 {
		d0 := a[i] - b[i]
		d1 := a[i + 1] - b[i + 1]
		d2 := a[i + 2] - b[i + 2]
		d3 := a[i + 3] - b[i + 3]
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
		i += 4
	}
	for i < a.len {
		d := a[i] - b[i]
		s0 += d * d
		i++
	}
	res := (s0 + s1) + (s2 + s3)
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2_squared distance')
	}
	return res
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
	norm := numeric.norm_l2(src, .reject) or { return map_numeric_err(err) }
	if !math.is_finite(norm) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector norm')
	}
	if norm == 0.0 {
		if zero_norm == .reject {
			return errors.new_literal(err_zero_norm, .invalid_input, 'cannot normalize zero-norm vector')
		}
		for i in 0 .. dst.len {
			dst[i] = 0.0
		}
		return 0.0
	}
	// Subnormal norms (< 1e-290) lose precision on direct src[i] / norm (e.g. [5e-324, 5e-324]
	// yields [1.0, 1.0] with norm sqrt(2)). Rescale by exact power of two 2^1024 (zero rounding)
	// without mutating dst until s_norm is validated, handling arbitrary src/dst memory overlap.
	src_addr := uint(src.data)
	dst_addr := uint(dst.data)
	copy_backward := dst_addr > src_addr && dst_addr < src_addr + uint(src.len) * sizeof(f64)
	if norm < 1e-290 {
		pow2_512 := math.f64_from_bits(u64(1023 + 512) << 52)
		mut scale := 0.0
		mut ssq := 1.0
		for i in 0 .. src.len {
			v := math.abs((src[i] * pow2_512) * pow2_512)
			if v != 0.0 {
				if scale < v {
					r := scale / v
					ssq = 1.0 + ssq * r * r
					scale = v
				} else {
					r := v / scale
					ssq += r * r
				}
			}
		}
		s_norm := scale * math.sqrt(ssq)
		if !math.is_finite(s_norm) || s_norm == 0.0 {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scaled vector norm')
		}
		if copy_backward {
			for i := src.len - 1; i >= 0; i-- {
				dst[i] = ((src[i] * pow2_512) * pow2_512) / s_norm
			}
		} else {
			for i in 0 .. src.len {
				dst[i] = ((src[i] * pow2_512) * pow2_512) / s_norm
			}
		}
		return norm
	}
	if copy_backward {
		for i := src.len - 1; i >= 0; i-- {
			dst[i] = src[i] / norm
		}
	} else {
		for i in 0 .. src.len {
			dst[i] = src[i] / norm
		}
	}
	return norm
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

// FilterPlanMode controls how HnswIndex.nearest_filtered chooses between exact filtered
// scanning and approximate HNSW graph traversal. Default .adaptive preserves zero drift.
pub enum FilterPlanMode {
	adaptive
	force_exact
	force_hnsw
}

// SearchPlanKind transparently reports the actual execution path taken by a vector search.
// Exact recall holds only for .exact_flat; all other plans are approximate or shortlist-reranked.
pub enum SearchPlanKind {
	exact_flat
	hnsw_graph
	hnsw_with_fallback
	quantized_approx
	quantized_reranked
}

// SearchResult owns the sorted top-k neighbors returned by nearest / nearest_filtered.
// Call destroy() idempotently under -gc none.
pub struct SearchResult {
mut:
	neighbors   []Neighbor
	visited     int
	plan        SearchPlanKind
	initialized bool
}

// new_search_result_with_plan validates neighbors, visited count, and explicit SearchPlanKind
// and constructs an owned SearchResult by deep-copying neighbors.
pub fn new_search_result_with_plan(neighbors []Neighbor, visited int, plan SearchPlanKind) !SearchResult {
	mut sr := new_search_result(neighbors, visited)!
	sr.plan = plan
	return sr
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
		plan:        .exact_flat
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

// plan_used reports which execution path produced this result (.exact_flat vs .hnsw_graph / .hnsw_with_fallback).
pub fn (r &SearchResult) plan_used() SearchPlanKind {
	if !r.initialized {
		return .exact_flat
	}
	return r.plan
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
	r.plan = .exact_flat
	r.initialized = false
}

// BatchSearchResult owns flat sorted top-k neighbors for a batch of Q queries returned by
// FlatIndex.nearest_batch / nearest_batch_filtered. Call destroy() idempotently under -gc none.
pub struct BatchSearchResult {
mut:
	neighbors   []Neighbor
	offsets     []int
	counts      []int
	q_count     int
	visited     int
	initialized bool
}

// is_valid reports whether r was initialized and not destroyed.
pub fn (r &BatchSearchResult) is_valid() bool {
	return r.initialized
}

// query_count returns the number of queries in this batch result (0 if uninitialized).
pub fn (r &BatchSearchResult) query_count() int {
	if !r.initialized {
		return 0
	}
	return r.q_count
}

// visited_nodes returns the total number of (query, vector) distance evaluations performed.
pub fn (r &BatchSearchResult) visited_nodes() int {
	if !r.initialized {
		return 0
	}
	return r.visited
}

// len_at returns the number of neighbors retained for query_idx.
pub fn (r &BatchSearchResult) len_at(query_idx int) !int {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'batch search result is uninitialized')
	}
	if query_idx < 0 || query_idx >= r.q_count {
		return errors.new_literal(err_not_found, .not_found, 'batch query index out of bounds')
	}
	return r.counts[query_idx]
}

// at returns the rank-th neighbor for query_idx.
pub fn (r &BatchSearchResult) at(query_idx int, rank int) !Neighbor {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'batch search result is uninitialized')
	}
	if query_idx < 0 || query_idx >= r.q_count {
		return errors.new_literal(err_not_found, .not_found, 'batch query index out of bounds')
	}
	cnt := r.counts[query_idx]
	if rank < 0 || rank >= cnt {
		return errors.new_literal(err_not_found, .not_found, 'batch neighbor rank out of bounds')
	}
	return r.neighbors[r.offsets[query_idx] + rank]
}

// neighbors_view_at returns a borrowed zero-copy slice of sorted neighbors for query_idx
// valid until r.destroy().
pub fn (r &BatchSearchResult) neighbors_view_at(query_idx int) ![]Neighbor {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'batch search result is uninitialized')
	}
	if query_idx < 0 || query_idx >= r.q_count {
		return errors.new_literal(err_not_found, .not_found, 'batch query index out of bounds')
	}
	off := r.offsets[query_idx]
	cnt := r.counts[query_idx]
	if cnt == 0 {
		return []Neighbor{}
	}
	return r.neighbors[off..off + cnt]
}

// destroy frees owned batch neighbor storage. Strictly idempotent under -gc none.
pub fn (mut r BatchSearchResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		if r.neighbors.cap > 0 {
			r.neighbors.free()
		}
		if r.offsets.cap > 0 {
			r.offsets.free()
		}
		if r.counts.cap > 0 {
			r.counts.free()
		}
	}
	r.neighbors = []Neighbor{}
	r.offsets = []int{}
	r.counts = []int{}
	r.q_count = 0
	r.visited = 0
	r.initialized = false
}

// HnswSearchOptions configures query-time beam width and filtered-search planner policy.
pub struct HnswSearchOptions {
pub:
	ef_search              int
	filter_plan            FilterPlanMode
	exact_filter_threshold int
}

// validate checks that ef_search is strictly positive and planner options are valid.
pub fn (o HnswSearchOptions) validate() ! {
	if o.ef_search < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'ef_search must be >= 1')
	}
	if o.exact_filter_threshold < 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'exact_filter_threshold must be >= 0')
	}
	if o.filter_plan != .adaptive && o.filter_plan != .force_exact && o.filter_plan != .force_hnsw {
		return errors.new_literal(err_invalid_options, .invalid_input, 'invalid filter_plan mode')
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
	if c.dim < 1 || u64(c.dim) > u64(max_u32) || c.max_vectors < 1 || c.max_containers < 1
		|| c.max_containers > 65536 || c.memory_budget_bytes == 0 {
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

struct FlatState {
mut:
	cfg              FlatConfig
	metric           Metric
	index_id         u64
	rev              u64
	vectors          []f64
	slot_ids         []VectorId
	slot_cap         int
	live_count       int
	id_to_slot       hash.HashMap[u64, int]
	live_bitmap      bitset.Bitmap
	live_containers  hash.HashMap[u64, int]
	budget           resources.Budget
	active_lease     resources.Lease
	has_active_lease bool
	used_bytes       u64
	closed           bool
}

// FlatIndex is a single-owner exact brute-force nearest-neighbor reference index.
// Call destroy() idempotently under -gc none.
pub struct FlatIndex {
mut:
	state       &FlatState = unsafe { nil }
	initialized bool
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
	if c.dim < 1 || u64(c.dim) > u64(max_u32) || c.m < 2 || c.ef_construction < c.m
		|| c.max_levels < 1 || c.max_levels > 32 || c.max_vectors < 1
		|| c.max_slots < c.max_vectors || c.max_containers < 1 || c.max_containers > 65536
		|| c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw bounds out of range')
	}
	if c.max_slots > max_i32 || u64(c.m) * 2 > u64(max_i32) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hnsw bounds exceed i32 wire limits')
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

struct HnswState {
mut:
	mtx              &sync.RwMutex = unsafe { nil }
	visited_mtx      &sync.Mutex   = unsafe { nil }
	visited_pool     []HnswVisited
	refs             i64
	closed           bool
	cfg              HnswConfig
	metric           Metric
	index_id         u64
	rev              u64
	rng              random.Rng
	budget           resources.Budget
	active_lease     resources.Lease
	has_active_lease bool
	used_bytes       u64
	vectors          []f64
	slot_norms       []f64
	slot_ids         []VectorId
	slot_levels      []int
	links            [][][]int
	slot_cap         int
	total_slots      int
	live_count       int
	tombstone_count  int
	entry_slot       int
	max_level        int
	id_to_slot       hash.HashMap[u64, int]
	live_ids         bitset.Bitmap
	live_containers  hash.HashMap[u64, int]
	slot_tombstones  bitset.Bitmap
	tomb_containers  hash.HashMap[u64, int]
}

// HnswIndex is a ref-counted HNSW approximate nearest-neighbor index with concurrent readers.
// The read/write lock and closed flag live in shared heap state; close() applies to all clones.
// Use clone_handle() for concurrent worker threads and call destroy() on each handle.
pub struct HnswIndex {
mut:
	state       &HnswState = unsafe { nil }
	initialized bool
}

fn check_unique_prefix_ids(items []Neighbor, count int) ! {
	if count <= 64 {
		for i in 0 .. count {
			if items[i].id == 0 {
				return errors.new_literal(err_invalid_id, .invalid_input, 'neighbor id must be non-zero')
			}
			for j := i + 1; j < count; j++ {
				if items[i].id == items[j].id {
					return errors.new_literal(err_duplicate_id, .conflict, 'duplicate neighbor id in evaluation prefix')
				}
			}
		}
		return
	}
	cap_pow2 := next_pow2_at_least_4(count * 2)
	mut seen := hash.new_hash_set[u64](hash.HashMapConfig{
		initial_cap:  cap_pow2
		max_cap:      cap_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{ k0: 0x123456789abcdef0, k1: 0x0fedcba987654321 }
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		seen.destroy()
	}
	for i in 0 .. count {
		if items[i].id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'neighbor id must be non-zero')
		}
		inserted := seen.insert(u64(items[i].id))!
		if !inserted {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate neighbor id in evaluation prefix')
		}
	}
}

fn count_prefix_hits(approx []Neighbor, approx_n int, exact []Neighbor, exact_n int) !int {
	mut hits := 0
	if exact_n <= 64 {
		for i in 0 .. approx_n {
			aid := approx[i].id
			for j in 0 .. exact_n {
				if aid == exact[j].id {
					hits++
					break
				}
			}
		}
		return hits
	}
	cap_pow2 := next_pow2_at_least_4(exact_n * 2)
	mut exact_set := hash.new_hash_set[u64](hash.HashMapConfig{
		initial_cap:  cap_pow2
		max_cap:      cap_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{ k0: 0x123456789abcdef0, k1: 0x0fedcba987654321 }
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		exact_set.destroy()
	}
	for j in 0 .. exact_n {
		_ = exact_set.insert(u64(exact[j].id))!
	}
	for i in 0 .. approx_n {
		if exact_set.contains(u64(approx[i].id)) {
			hits++
		}
	}
	return hits
}

// recall_at_k computes |approx[..min(k,len)] ∩ exact[..min(k,len)]| / min(k, exact.len).
// Fails closed on k <= 0 or duplicate IDs within either prefix.
pub fn recall_at_k(approx []Neighbor, exact []Neighbor, k int) !f64 {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	approx_n := if approx.len < k { approx.len } else { k }
	exact_n := if exact.len < k { exact.len } else { k }
	check_unique_prefix_ids(approx, approx_n)!
	check_unique_prefix_ids(exact, exact_n)!
	if exact_n == 0 {
		return 0.0
	}
	hits := count_prefix_hits(approx, approx_n, exact, exact_n)!
	return f64(hits) / f64(exact_n)
}

// precision_at_k computes |approx[..min(k,len)] ∩ exact[..min(k,len)]| / k.
// Fails closed on k <= 0 or duplicate IDs within either prefix.
pub fn precision_at_k(approx []Neighbor, exact []Neighbor, k int) !f64 {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	approx_n := if approx.len < k { approx.len } else { k }
	exact_n := if exact.len < k { exact.len } else { k }
	check_unique_prefix_ids(approx, approx_n)!
	check_unique_prefix_ids(exact, exact_n)!
	hits := count_prefix_hits(approx, approx_n, exact, exact_n)!
	return f64(hits) / f64(k)
}

// ============================================================================
// Shared internal helpers
// ============================================================================

struct VectorIdCounter {
mut:
	next u64 = 1
}

const vector_id_counter = VectorIdCounter{}

fn next_vector_index_id() u64 {
	ptr := unsafe { &u64(&vector_id_counter.next) }
	return u64(stdatomic.add_u64(ptr, 1))
}

fn next_pow2_at_least_4(n int) int {
	cap_limit := u64(1073741824)
	target := if n <= 0 {
		u64(4)
	} else if u64(n) > cap_limit {
		cap_limit
	} else {
		u64(n)
	}
	mut p := u64(4)
	for p < target && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn next_pow2_doubled(count int) int {
	cap_limit := u64(1073741824)
	target := if count <= 0 {
		u64(4)
	} else if u64(count) >= cap_limit / u64(2) {
		cap_limit
	} else {
		u64(count) * u64(2)
	}
	mut p := u64(4)
	for p < target && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn check_ctx(ctx &bctx.Context) ! {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid or uninitialized context')
	}
	ctx.check() or {
		code := errors.code_of(err)
		cat := errors.category_of(err)
		errors.destroy_error(err)
		if code == bctx.err_canceled || cat == .canceled {
			return errors.new_literal(err_canceled, .canceled, 'operation canceled by context')
		}
		if code == bctx.err_deadline_exceeded || cat == .timeout {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'operation deadline exceeded')
		}
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid context state')
	}
}

fn validate_vec(vec []f64, dim int) ! {
	if vec.len == 0 || vec.len != dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimension mismatch')
	}
	for v in vec {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector coordinate')
		}
	}
}

fn prepare_vec_into(src []f64, mut dst []f64, dim int, metric MetricKind, norm_pol NormalizeInputPolicy, zero_norm ZeroNormPolicy) ! {
	validate_vec(src, dim)!
	if norm_pol == .l2_normalize {
		_ = normalize_into(src, mut dst, zero_norm)!
		return
	}
	if metric == .cosine && zero_norm == .reject {
		na := numeric.norm_l2(src, .reject) or { return map_numeric_err(err) }
		if na == 0.0 {
			return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector in cosine metric')
		}
	}
	for i in 0 .. dim {
		dst[i] = src[i]
	}
}

fn alloc_budget(limit_bytes u64) !resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(limit_bytes)
			hard: resources.finite_limit(limit_bytes)
		}
		max_active_leases: 64
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize memory budget')
	}
}

fn new_container_map(max_containers int) !hash.HashMap[u64, int] {
	max_pow2 := next_pow2_at_least_4(max_containers * 2)
	init_pow2 := if max_pow2 < 16 { max_pow2 } else { 16 }
	return hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x6a09e667f3bcc908)
			k1: u64(0xbb67ae8584caa73b)
		}
	}, hash.hash_u64_key, hash.eq_u64)
}

fn can_add_to_bitmap(bm &bitset.Bitmap, containers &hash.HashMap[u64, int], id u32, max_containers int) bool {
	if bm.contains(id) {
		return true
	}
	if bm.container_count() < max_containers {
		return true
	}
	return containers.contains(u64(id >> 16))
}

fn record_bitmap_add(mut containers hash.HashMap[u64, int], id u32) ! {
	key := u64(id >> 16)
	cur := containers.get(key) or { 0 }
	containers.set(key, cur + 1) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'bitmap container tracking capacity exceeded')
	}
}

fn record_bitmap_remove(mut containers hash.HashMap[u64, int], id u32) {
	key := u64(id >> 16)
	if cur := containers.get(key) {
		if cur <= 1 {
			_ = containers.remove(key)
		} else {
			containers.set(key, cur - 1) or { errors.destroy_error(err) }
		}
	}
}

fn cmp_max_id_asc(a Neighbor, b Neighbor) int {
	c := compare_neighbors(a, b, .id_asc) or {
		errors.destroy_error(err)
		return 0
	}
	return -c
}

fn cmp_max_id_desc(a Neighbor, b Neighbor) int {
	c := compare_neighbors(a, b, .id_desc) or {
		errors.destroy_error(err)
		return 0
	}
	return -c
}

fn cmp_min_id_asc(a Neighbor, b Neighbor) int {
	return compare_neighbors(a, b, .id_asc) or {
		errors.destroy_error(err)
		return 0
	}
}

fn cmp_min_id_desc(a Neighbor, b Neighbor) int {
	return compare_neighbors(a, b, .id_desc) or {
		errors.destroy_error(err)
		return 0
	}
}

fn sort_neighbors_asc(mut arr []Neighbor, tie_break TieBreakPolicy) {
	n := arr.len
	if n <= 1 {
		return
	}
	for i := 1; i < n; i++ {
		key := arr[i]
		mut j := i - 1
		for j >= 0 {
			c := compare_neighbors(arr[j], key, tie_break) or {
				errors.destroy_error(err)
				break
			}
			if c <= 0 {
				break
			}
			arr[j + 1] = arr[j]
			j--
		}
		arr[j + 1] = key
	}
}

fn map_store_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == storage.err_canceled {
		return errors.new_literal(err_canceled, .canceled, 'storage operation canceled')
	}
	if code == storage.err_deadline_exceeded {
		return errors.new_literal(err_deadline_exceeded, .timeout, 'storage operation deadline exceeded')
	}
	if code == storage.err_invalid_context {
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid context for storage')
	}
	return errors.new_literal(err_storage_failed, .unavailable, 'underlying storage operation failed')
}

fn read_store_bytes(ctx &bctx.Context, mut st storage.Store, key []u8) ![]u8 {
	check_ctx(ctx)!
	mut tx := st.begin(ctx, storage.TxOptions{
		access:     .read_only
		isolation:  .snapshot_isolation
		durability: .memory_only
	}) or { return map_store_err(err) }
	defer {
		tx.destroy()
	}
	mut gr := tx.get(key) or { return map_store_err(err) }
	defer {
		gr.destroy()
	}
	if !gr.is_found() {
		return errors.new_literal(err_not_found, .not_found, 'vector snapshot key not found in store')
	}
	view := gr.value_view()
	mut out := []u8{len: view.len, cap: view.len}
	for i in 0 .. view.len {
		out[i] = view[i]
	}
	tx.rollback() or { errors.destroy_error(err) }
	return out
}

fn write_store_bytes(ctx &bctx.Context, mut st storage.Store, key []u8, data []u8, durability pages.DurabilityMode) !u64 {
	check_ctx(ctx)!
	mut tx := st.begin(ctx, storage.TxOptions{
		access:     .read_write
		isolation:  .snapshot_isolation
		durability: durability
	}) or { return map_store_err(err) }
	defer {
		tx.destroy()
	}
	tx.put(key, data) or { return map_store_err(err) }
	ts := tx.commit() or { return map_store_err(err) }
	return ts
}
