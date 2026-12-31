// Module fuzzy provides exact top-k fuzzy term retrieval over a bounded vocabulary
// with an explicit UnitKind (.bytes, .codepoints, .graphemes) fixed prior to indexing,
// versioned Unicode analysis via search.analyzer, and dynamic-threshold scanning
// backed by kernels.edit (Myers 64-bit bit-vectors for patterns <= 64 units and
// Ukkonen banded DP fallback for longer patterns).
// Layer 1: imports search.analyzer only within search.*.
module fuzzy

import base.context as bctx
import base.errors
import base.resources
import codec.text as ctext
import collections.hash
import search.analyzer
import sync
import sync.stdatomic

// Binary/API format version for search.fuzzy metadata.
pub const fuzzy_format_version = u16(1)

// Maximum supported max_terms ceiling (ensures checked u64 hash-table sizing with load <= 0.5).
pub const max_supported_terms = 268435456

// Local stable error codes for module search.fuzzy (110500..110599).
pub const err_invalid_config = 110501
pub const err_uninitialized = 110502
pub const err_closed = 110503
pub const err_invalid_term_id = 110504
pub const err_duplicate_term = 110505
pub const err_not_found = 110506
pub const err_invalid_query = 110507
pub const err_limit_exceeded = 110508
pub const err_invalid_utf8 = 110509
pub const err_canceled = 110510
pub const err_deadline_exceeded = 110511
pub const err_invalid_context = 110512
pub const err_unsupported_metric = 110513

// TermId uniquely identifies a vocabulary entry in a fuzzy.Index (0 is invalid).
pub type TermId = u32

// RemoveResult reports whether remove() deleted an existing vocabulary entry.
// Returning a struct rather than !bool avoids V 0.5.3 -gc none narrow-scalar memdup leaks.
pub struct RemoveResult {
pub:
	removed bool
}

// UnitKind selects the single edit-distance symbol unit fixed before indexing.
// Zero value .unset fails closed.
pub enum UnitKind {
	unset
	bytes
	codepoints
	graphemes
}

// TieBreakPolicy selects deterministic ordering for equal edit distances.
// Zero value .unset fails closed.
pub enum TieBreakPolicy {
	unset
	term_id_asc
	term_id_desc
}

// IndexConfig configures a fuzzy.Index. Zero value fails closed on validate().
pub struct IndexConfig {
pub:
	analyzer            analyzer.AnalyzerConfig
	unicode_profile     ctext.UnicodeProfile
	unit                UnitKind
	tie_break           TieBreakPolicy
	max_terms           int
	max_term_units      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
}

fn validate_fuzzy_profile(profile ctext.UnicodeProfile) ! {
	profile.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'unicode profile must not be unset')
	}
}

fn map_analyzer_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == analyzer.err_invalid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in term')
	}
	if code == analyzer.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'analyzer limit exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'analyzer configuration error')
}

fn map_text_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == ctext.err_invalid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 text')
	}
	if code == ctext.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'text limit exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'text segmentation error')
}

// validate checks every policy enum, analyzer config, profile, and positive bound.
pub fn (c IndexConfig) validate() ! {
	c.analyzer.validate() or { return map_analyzer_err(err) }
	validate_fuzzy_profile(c.unicode_profile)!
	if c.unit == .unset || c.tie_break == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy policy enum is unset')
	}
	if c.max_terms < 1 || c.max_terms > max_supported_terms || c.max_term_units < 1
		|| c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy index bounds out of range')
	}
}

// SearchOptions configures top-k cap and maximum edit distance for fuzzy.Index.search.
// Zero value fails closed because top_k == 0.
pub struct SearchOptions {
pub:
	top_k        int
	max_distance int
}

// validate checks top_k >= 1 and max_distance >= 0.
pub fn (o SearchOptions) validate() ! {
	if o.top_k < 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy top_k must be >= 1')
	}
	if o.max_distance < 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy max_distance must be >= 0')
	}
}

// SearchHit represents one matched vocabulary term ranked by (distance ASC, tie_break).
pub struct SearchHit {
pub:
	term_id  TermId
	distance int
	unit_len int
}

struct HitSpan {
	off int
	len int
}

// SearchResult owns the sorted top-k SearchHits, matched analyzed term bytes, and scan telemetry.
// Call destroy() idempotently under -gc none.
pub struct SearchResult {
mut:
	hits        []SearchHit
	spans       []HitSpan
	term_buf    []u8
	scanned     int
	evaluated   int
	final_thr   int
	rev         u64
	initialized bool
}

// is_valid reports whether r was produced by a valid search and not destroyed.
pub fn (r &SearchResult) is_valid() bool {
	return r.initialized
}

// len returns the number of top-k hits retained (<= top_k).
pub fn (r &SearchResult) len() int {
	if !r.initialized {
		return 0
	}
	return r.hits.len
}

// terms_scanned returns the number of live vocabulary terms inspected during the scan.
pub fn (r &SearchResult) terms_scanned() int {
	if !r.initialized {
		return 0
	}
	return r.scanned
}

// candidates_evaluated returns the number of terms passing the length lower bound
// that invoked exact edit-distance evaluation.
pub fn (r &SearchResult) candidates_evaluated() int {
	if !r.initialized {
		return 0
	}
	return r.evaluated
}

// final_threshold returns the dynamic distance threshold at the end of the scan
// (<= opts.max_distance; tightens to worst.distance once top_k hits are filled).
pub fn (r &SearchResult) final_threshold() int {
	if !r.initialized {
		return 0
	}
	return r.final_thr
}

// snapshot_rev returns the index revision observed when this result was computed.
pub fn (r &SearchResult) snapshot_rev() u64 {
	if !r.initialized {
		return 0
	}
	return r.rev
}

// at returns the SearchHit at index, failing with err_not_found if out of range.
pub fn (r &SearchResult) at(index int) !SearchHit {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy search result is uninitialized')
	}
	if index < 0 || index >= r.hits.len {
		return errors.new_literal(err_not_found, .not_found, 'fuzzy hit index out of bounds')
	}
	return r.hits[index]
}

// hits_view returns a borrowed zero-copy slice of sorted hits valid until destroy().
pub fn (r &SearchResult) hits_view() []SearchHit {
	if !r.initialized {
		return []SearchHit{}
	}
	return r.hits
}

// term_bytes returns a borrowed zero-copy UTF-8 byte view of the analyzed term for hit index.
pub fn (r &SearchResult) term_bytes(index int) ![]u8 {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy search result is uninitialized')
	}
	if index < 0 || index >= r.spans.len {
		return errors.new_literal(err_not_found, .not_found, 'fuzzy hit index out of bounds')
	}
	sp := r.spans[index]
	return r.term_buf[sp.off..sp.off + sp.len]
}

// term_str returns a borrowed zero-copy NUL-terminated string view of the analyzed term for hit index;
// never free directly, valid strictly while r is alive.
pub fn (r &SearchResult) term_str(index int) !string {
	raw := r.term_bytes(index)!
	if raw.len == 0 {
		return ''
	}
	return unsafe { tos(raw.data, raw.len) }
}

// destroy frees owned hit and term buffers. Strictly idempotent under -gc none.
pub fn (mut r SearchResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		if r.hits.cap > 0 {
			r.hits.free()
		}
		if r.spans.cap > 0 {
			r.spans.free()
		}
		if r.term_buf.cap > 0 {
			r.term_buf.free()
		}
	}
	r.hits = []SearchHit{}
	r.spans = []HitSpan{}
	r.term_buf = []u8{}
	r.scanned = 0
	r.evaluated = 0
	r.final_thr = 0
	r.rev = 0
	r.initialized = false
}

// IndexStats reports descriptive counts, unit kind, revision, and memory budget usage.
pub struct IndexStats {
pub:
	term_count         int
	unit_kind          UnitKind
	unicode_profile    ctext.UnicodeProfile
	revision           u64
	memory_used_bytes  u64
	memory_limit_bytes u64
}

struct TermSlot {
mut:
	id       TermId
	unit_len int
	byte_off int
	byte_len int
	sym_off  int
	live     bool
}

struct ClusterEntry {
mut:
	off         int
	len         int
	hash        u64
	next_bucket int
}

struct FuzzyData {
mut:
	az                  analyzer.Analyzer
	profile             ctext.UnicodeProfile
	unit                UnitKind
	tie_break           TieBreakPolicy
	max_terms           int
	max_term_units      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
	hb                  hash.HashBuilder
	budget              resources.Budget
	active_lease        resources.Lease
	has_active_lease    bool
	used_bytes          u64
	aux_bytes           u64
	cluster_epoch       u64
	cluster_bytes       u64
	dead_term_bytes     u64
	dead_sym_bytes      u64
	cluster_max_cap     int
	cluster_max_entries int
	slots               []TermSlot
	free_slots          []int
	id_map              hash.HashMap[u64, int]
	term_buf            []u8
	sym_buf             []u32
	cluster_buf         []u8
	clusters            []ClusterEntry
	cluster_buckets     hash.HashMap[u64, int]
	live_term_count     int
}

struct FuzzyState {
mut:
	mtx    &sync.Mutex = unsafe { nil }
	refs   i64
	closed bool
	rev    u64
	az_fp  u64
	data   FuzzyData
}

fn next_pow2_at_least_4_u64(n u64, cap_limit u64) int {
	mut p := u64(4)
	for p < n && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn bytes_equal_u8(a []u8, b []u8) bool {
	if a.len != b.len {
		return false
	}
	for i in 0 .. a.len {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn slice_equal_u32(a []u32, b []u32) bool {
	if a.len != b.len {
		return false
	}
	for i in 0 .. a.len {
		if a[i] != b[i] {
			return false
		}
	}
	return true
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

fn alloc_budget(limit_bytes u64) !resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(limit_bytes)
			hard: resources.finite_limit(limit_bytes)
		}
		max_active_leases: 32
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize fuzzy memory budget')
	}
}

fn sync_active_lease_locked(mut d FuzzyData, new_used_bytes u64) ! {
	if new_used_bytes > max_u64 - d.aux_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy memory_budget_bytes overflow')
	}
	total_bytes := new_used_bytes + d.aux_bytes
	if total_bytes == 0 {
		if d.has_active_lease {
			d.active_lease.close()
			d.has_active_lease = false
		}
		d.used_bytes = 0
		return
	}
	if d.has_active_lease && d.active_lease.amount() == total_bytes {
		d.used_bytes = new_used_bytes
		return
	}
	if d.has_active_lease {
		d.active_lease.close()
		d.has_active_lease = false
	}
	lease := d.budget.acquire(total_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy memory_budget_bytes exceeded')
	}
	d.active_lease = lease
	d.has_active_lease = true
	d.used_bytes = new_used_bytes
}

fn sync_aux_bytes_locked(mut d FuzzyData, new_aux_bytes u64) ! {
	prev_aux := d.aux_bytes
	d.aux_bytes = new_aux_bytes
	sync_active_lease_locked(mut d, d.used_bytes) or {
		d.aux_bytes = prev_aux
		sync_active_lease_locked(mut d, d.used_bytes) or { errors.destroy_error(err) }
		return err
	}
}

fn slot_footprint_bytes(unit UnitKind, byte_len int, unit_len int) u64 {
	sym_bytes := if unit == .bytes { u64(0) } else { u64(unit_len) * u64(4) }
	return u64(32) + u64(byte_len) + u64(1) + sym_bytes
}

fn (d &FuzzyData) find_cluster_id(raw []u8) u32 {
	h := d.hb.hash_bytes(raw)
	mut idx := d.cluster_buckets.get(h) or { return 0 }
	for idx >= 0 {
		c := d.clusters[idx]
		if c.len == raw.len {
			mut eq := true
			for i in 0 .. raw.len {
				if d.cluster_buf[c.off + i] != raw[i] {
					eq = false
					break
				}
			}
			if eq {
				return u32(idx + 1)
			}
		}
		idx = c.next_bucket
	}
	return 0
}

fn (mut d FuzzyData) intern_cluster_locked(raw []u8) !u32 {
	existing := d.find_cluster_id(raw)
	if existing != 0 {
		return existing
	}
	h := d.hb.hash_bytes(raw)
	slot := d.clusters.len
	off := d.cluster_buf.len
	for b in raw {
		d.cluster_buf << b
	}
	old_head := d.cluster_buckets.get(h) or { -1 }
	d.clusters << ClusterEntry{
		off:         off
		len:         raw.len
		hash:        h
		next_bucket: old_head
	}
	d.cluster_buckets.set(h, slot) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'cluster table capacity exceeded')
	}
	return u32(slot + 1)
}

fn init_fuzzy_data(cfg IndexConfig) !FuzzyData {
	mut az := analyzer.new_analyzer_with_profile(cfg.analyzer, cfg.unicode_profile) or {
		return map_analyzer_err(err)
	}
	mut ok := false
	defer {
		if !ok {
			az.destroy()
		}
	}
	id_pow2 := next_pow2_at_least_4_u64(u64(cfg.max_terms) * u64(2), u64(1073741824))
	id_init := if id_pow2 < 16 { id_pow2 } else { 16 }
	mut id_map := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  id_init
		max_cap:      id_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize fuzzy id_map')
	}
	defer {
		if !ok {
			id_map.destroy()
		}
	}
	// Checked u64 sizing from max_terms * max_term_units * 2 (capped at 1,048,576 buckets;
	// initial_cap remains 16 so memory scales strictly with live clusters).
	cl_limit := u64(1048576)
	cl_need := if u64(cfg.max_terms) > cl_limit / u64(cfg.max_term_units) {
		cl_limit
	} else {
		prod := u64(cfg.max_terms) * u64(cfg.max_term_units)
		if prod > cl_limit / u64(2) { cl_limit } else { prod * u64(2) }
	}
	cl_pow2 := next_pow2_at_least_4_u64(cl_need, cl_limit)
	cl_init := if cl_pow2 < 16 { cl_pow2 } else { 16 }
	cl_max_entries := (cl_pow2 * 3) / 4
	mut cluster_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  cl_init
		max_cap:      cl_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize cluster map')
	}
	defer {
		if !ok {
			cluster_buckets.destroy()
		}
	}
	mut budget := alloc_budget(cfg.memory_budget_bytes)!
	mut slots := []TermSlot{}
	mut free_slots := []int{}
	mut term_buf := []u8{}
	mut sym_buf := []u32{}
	mut cluster_buf := []u8{}
	mut clusters := []ClusterEntry{}
	unsafe {
		slots.flags.set(.noslices)
		free_slots.flags.set(.noslices)
		term_buf.flags.set(.noslices)
		sym_buf.flags.set(.noslices)
		cluster_buf.flags.set(.noslices)
		clusters.flags.set(.noslices)
	}
	ok = true
	return FuzzyData{
		az:                  az
		profile:             cfg.unicode_profile
		unit:                cfg.unit
		tie_break:           cfg.tie_break
		max_terms:           cfg.max_terms
		max_term_units:      cfg.max_term_units
		memory_budget_bytes: cfg.memory_budget_bytes
		hash_seed:           cfg.hash_seed
		hb:                  hash.new_hash_builder(cfg.hash_seed)
		budget:              budget
		cluster_max_cap:     cl_pow2
		cluster_max_entries: cl_max_entries
		slots:               slots
		free_slots:          free_slots
		id_map:              id_map
		term_buf:            term_buf
		sym_buf:             sym_buf
		cluster_buf:         cluster_buf
		clusters:            clusters
		cluster_buckets:     cluster_buckets
	}
}

fn free_fuzzy_data(mut d FuzzyData) {
	if d.has_active_lease {
		d.active_lease.close()
		d.has_active_lease = false
	}
	d.used_bytes = 0
	unsafe {
		if d.slots.cap > 0 {
			d.slots.free()
		}
		if d.free_slots.cap > 0 {
			d.free_slots.free()
		}
		if d.term_buf.cap > 0 {
			d.term_buf.free()
		}
		if d.sym_buf.cap > 0 {
			d.sym_buf.free()
		}
		if d.cluster_buf.cap > 0 {
			d.cluster_buf.free()
		}
		if d.clusters.cap > 0 {
			d.clusters.free()
		}
	}
	d.id_map.destroy()
	d.cluster_buckets.destroy()
	d.budget.destroy()
	d.az.destroy()
}

fn new_fuzzy_state(cfg IndexConfig) !&FuzzyState {
	cfg.validate()!
	data := init_fuzzy_data(cfg)!
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	return &FuzzyState{
		mtx:    mtx
		refs:   1
		closed: false
		rev:    1
		az_fp:  az_fp
		data:   data
	}
}

fn free_fuzzy_state(mut st FuzzyState) {
	free_fuzzy_data(mut st.data)
	st.mtx.destroy()
	unsafe {
		free(st.mtx)
		free(st)
	}
}

fn reset_clusters_empty_locked(mut d FuzzyData) {
	if d.clusters.len == 0 && d.cluster_bytes == 0 {
		return
	}
	cl_init := if d.cluster_max_cap < 16 { d.cluster_max_cap } else { 16 }
	fresh := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  cl_init
		max_cap:      d.cluster_max_cap
		max_load_num: 3
		max_load_den: 4
		seed:         d.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return
	}
	d.cluster_buckets.destroy()
	d.cluster_buckets = fresh
	d.cluster_buf.clear()
	d.clusters.clear()
	d.cluster_bytes = 0
	d.cluster_epoch++
}

fn rebuild_slot_graphemes_into(d &FuzzyData, tb []u8, mut next_buf []u8, mut next_clusters []ClusterEntry, mut next_buckets hash.HashMap[u64, int], mut next_sym []u32, mut new_cl_bytes &u64) ! {
	tv := ctext.view_bytes(tb) or { return map_text_err(err) }
	mut it := tv.graphemes_with_profile(d.profile) or { return map_text_err(err) }
	for {
		g := it.next() or { break }
		g_slice := unsafe { (&u8(tb.data) + g.start).vbytes(g.end - g.start) }
		h := d.hb.hash_bytes(g_slice)
		mut idx := next_buckets.get(h) or { -1 }
		mut found := u32(0)
		for idx >= 0 {
			c := next_clusters[idx]
			if c.len == g_slice.len {
				mut eq := true
				for k in 0 .. g_slice.len {
					if next_buf[c.off + k] != g_slice[k] {
						eq = false
						break
					}
				}
				if eq {
					found = u32(idx + 1)
					break
				}
			}
			idx = c.next_bucket
		}
		if found == 0 {
			cslot := next_clusters.len
			coff := next_buf.len
			for b in g_slice {
				next_buf << b
			}
			old_head := next_buckets.get(h) or { -1 }
			next_clusters << ClusterEntry{
				off:         coff
				len:         g_slice.len
				hash:        h
				next_bucket: old_head
			}
			next_buckets.set(h, cslot) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'cluster table capacity exceeded')
			}
			unsafe {
				*new_cl_bytes += u64(24) + u64(g_slice.len)
			}
			found = u32(cslot + 1)
		}
		next_sym << found
	}
}

// rebuild_live_clusters_locked reclaims dead grapheme clusters left behind by prior remove/upsert
// churn, updating sym_buf, cluster tables, and exact memory budget charges atomically.
fn rebuild_live_clusters_locked(mut d FuzzyData) ! {
	if d.unit != .graphemes {
		return
	}
	if d.live_term_count == 0 {
		reset_clusters_empty_locked(mut d)
		sync_active_lease_locked(mut d, 0)!
		return
	}
	cl_init := if d.cluster_max_cap < 16 { d.cluster_max_cap } else { 16 }
	mut next_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  cl_init
		max_cap:      d.cluster_max_cap
		max_load_num: 3
		max_load_den: 4
		seed:         d.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'failed to allocate cluster table')
	}
	mut live_s := 0
	mut live_slot_bytes := u64(0)
	for sl in d.slots {
		if sl.live {
			live_s += sl.unit_len
			live_slot_bytes += slot_footprint_bytes(d.unit, sl.byte_len, sl.unit_len)
		}
	}
	mut next_buf := []u8{cap: if d.cluster_buf.len > 16 { d.cluster_buf.len } else { 16 }}
	mut next_clusters := []ClusterEntry{cap: if d.clusters.len > 8 { d.clusters.len } else { 8 }}
	mut next_sym := []u32{cap: if live_s > 0 { live_s } else { 16 }}
	mut next_offs := []int{len: d.slots.len, cap: d.slots.len}
	unsafe {
		next_buf.flags.set(.noslices)
		next_clusters.flags.set(.noslices)
		next_sym.flags.set(.noslices)
	}
	mut ok := false
	defer {
		unsafe {
			if next_offs.cap > 0 {
				next_offs.free()
			}
			if !ok {
				if next_buf.cap > 0 {
					next_buf.free()
				}
				if next_clusters.cap > 0 {
					next_clusters.free()
				}
				if next_sym.cap > 0 {
					next_sym.free()
				}
			}
		}
		if !ok {
			next_buckets.destroy()
		}
	}
	mut new_cl_bytes := u64(0)
	for i in 0 .. d.slots.len {
		if !d.slots[i].live {
			continue
		}
		next_offs[i] = next_sym.len
		tb := unsafe { (&u8(d.term_buf.data) + d.slots[i].byte_off).vbytes(d.slots[i].byte_len) }
		rebuild_slot_graphemes_into(d, tb, mut next_buf, mut next_clusters, mut next_buckets,
			mut next_sym, mut &new_cl_bytes)!
	}
	for i in 0 .. d.slots.len {
		if d.slots[i].live {
			d.slots[i].sym_off = next_offs[i]
		}
	}
	unsafe {
		if d.cluster_buf.cap > 0 {
			d.cluster_buf.free()
		}
		if d.clusters.cap > 0 {
			d.clusters.free()
		}
		if d.sym_buf.cap > 0 {
			d.sym_buf.free()
		}
	}
	d.cluster_buckets.destroy()
	d.cluster_buf = next_buf
	d.clusters = next_clusters
	d.cluster_buckets = next_buckets
	d.sym_buf = next_sym
	d.dead_sym_bytes = 0
	d.cluster_bytes = new_cl_bytes
	d.cluster_epoch++
	ok = true
	sync_active_lease_locked(mut d, live_slot_bytes + new_cl_bytes)!
}

fn maybe_compact_arenas_locked(mut d FuzzyData) {
	if d.live_term_count == 0 {
		d.term_buf.clear()
		d.sym_buf.clear()
		d.dead_term_bytes = 0
		d.dead_sym_bytes = 0
		if d.unit == .graphemes {
			reset_clusters_empty_locked(mut d)
			sync_active_lease_locked(mut d, 0) or { errors.destroy_error(err) }
		}
		return
	}
	if d.dead_term_bytes >= 4096 && d.dead_term_bytes > u64(d.term_buf.len) / u64(2) {
		mut live_b := 0
		for sl in d.slots {
			if sl.live {
				live_b += sl.byte_len + 1
			}
		}
		mut next_buf := []u8{cap: if live_b > 0 { live_b } else { 16 }}
		unsafe { next_buf.flags.set(.noslices) }
		for i in 0 .. d.slots.len {
			if !d.slots[i].live {
				continue
			}
			old_off := d.slots[i].byte_off
			blen := d.slots[i].byte_len
			new_off := next_buf.len
			for j in 0 .. blen {
				next_buf << d.term_buf[old_off + j]
			}
			next_buf << u8(0)
			d.slots[i].byte_off = new_off
		}
		unsafe {
			if d.term_buf.cap > 0 {
				d.term_buf.free()
			}
		}
		d.term_buf = next_buf
		d.dead_term_bytes = 0
	}
	if d.unit != .bytes && d.dead_sym_bytes >= 4096
		&& d.dead_sym_bytes > u64(d.sym_buf.len) * u64(2) {
		mut live_s := 0
		for sl in d.slots {
			if sl.live {
				live_s += sl.unit_len
			}
		}
		mut next_sym := []u32{cap: if live_s > 0 { live_s } else { 16 }}
		unsafe { next_sym.flags.set(.noslices) }
		for i in 0 .. d.slots.len {
			if !d.slots[i].live {
				continue
			}
			old_off := d.slots[i].sym_off
			ulen := d.slots[i].unit_len
			new_off := next_sym.len
			for j in 0 .. ulen {
				next_sym << d.sym_buf[old_off + j]
			}
			d.slots[i].sym_off = new_off
		}
		unsafe {
			if d.sym_buf.cap > 0 {
				d.sym_buf.free()
			}
		}
		d.sym_buf = next_sym
		d.dead_sym_bytes = 0
	}
}

struct SpanPair {
	start    int
	end      int
	prev_new int
}

fn encode_codepoints_into(tb []u8, max_units int, mut syms []u32) !int {
	tv := ctext.view_bytes(tb) or { return map_text_err(err) }
	mut it := tv.codepoints()
	for {
		sp := it.next() or { break }
		if syms.len >= max_units {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
		}
		syms << sp.cp
	}
	return syms.len
}

fn encode_graphemes_spans_into(d &FuzzyData, tb []u8, max_units int, mut g_spans []SpanPair) !(int, int, u64) {
	g_spans.clear()
	tv := ctext.view_bytes(tb) or { return map_text_err(err) }
	mut it := tv.graphemes_with_profile(d.profile) or { return map_text_err(err) }
	mut last_new := -1
	mut new_count := 0
	mut new_cluster_bytes := u64(0)
	for {
		g := it.next() or { break }
		if g_spans.len >= max_units {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
		}
		mut prev_new := -1
		g_slice := unsafe { (&u8(tb.data) + g.start).vbytes(g.end - g.start) }
		if d.find_cluster_id(g_slice) == 0 {
			mut dup := false
			for idx := last_new; idx >= 0; idx = g_spans[idx].prev_new {
				prev := g_spans[idx]
				prev_slice := unsafe { (&u8(tb.data) + prev.start).vbytes(prev.end - prev.start) }
				if bytes_equal_u8(prev_slice, g_slice) {
					dup = true
					break
				}
			}
			if !dup {
				prev_new = last_new
				last_new = g_spans.len
				new_count++
				new_cluster_bytes += u64(24) + u64(g.end - g.start)
			}
		}
		g_spans << SpanPair{
			start:    g.start
			end:      g.end
			prev_new: prev_new
		}
	}
	return g_spans.len, new_count, new_cluster_bytes
}

fn commit_graphemes_locked(mut d FuzzyData, tb []u8, g_spans []SpanPair, mut syms []u32) ! {
	for sp in g_spans {
		g_slice := unsafe { (&u8(tb.data) + sp.start).vbytes(sp.end - sp.start) }
		cid := d.intern_cluster_locked(g_slice)!
		syms << cid
	}
}

fn extract_slot_syms_into(d &FuzzyData, slot_idx int, mut out []u32) {
	out.clear()
	sl := d.slots[slot_idx]
	if d.unit == .bytes {
		for i in 0 .. sl.byte_len {
			out << u32(d.term_buf[sl.byte_off + i])
		}
	} else {
		for i in 0 .. sl.unit_len {
			out << d.sym_buf[sl.sym_off + i]
		}
	}
}

// preview_analyzed_unit_len validates UTF-8 and analyzes raw_term once to return its exact
// post-normalization symbol count (capped by max_term_units), preventing Unicode expansion
// (e.g. NFD) from underestimating auxiliary index capacity or memory budget during preflight.
fn preview_analyzed_unit_len(d &FuzzyData, raw_term string) !int {
	_ = ctext.view(raw_term) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in fuzzy term')
	}
	if raw_term == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term must not be empty')
	}
	mut ts := d.az.analyze(raw_term) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term produced zero analyzed tokens')
	}
	if ts.len() > 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term must analyze to a single token')
	}
	tb := ts.term_bytes(0) or { return map_analyzer_err(err) }
	if tb.len == 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'analyzed fuzzy term is empty')
	}
	match d.unit {
		.bytes {
			if tb.len > d.max_term_units {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
			}
			return tb.len
		}
		.codepoints {
			tv := ctext.view_bytes(tb) or { return map_text_err(err) }
			mut it := tv.codepoints()
			mut cnt := 0
			for {
				_ = it.next() or { break }
				cnt++
				if cnt > d.max_term_units {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
				}
			}
			return cnt
		}
		.graphemes {
			tv := ctext.view_bytes(tb) or { return map_text_err(err) }
			mut it := tv.graphemes_with_profile(d.profile) or { return map_text_err(err) }
			mut cnt := 0
			for {
				_ = it.next() or { break }
				cnt++
				if cnt > d.max_term_units {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
				}
			}
			return cnt
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy unit kind is unset')
		}
	}
}

fn add_or_upsert_locked(mut st FuzzyState, term_id TermId, raw_term string, is_upsert bool) ! {
	_ = add_or_upsert_slot_locked(mut st, term_id, raw_term, is_upsert, u64(0))!
}

fn add_or_upsert_slot_locked(mut st FuzzyState, term_id TermId, raw_term string, is_upsert bool, extra_aux_bytes u64) !int {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'fuzzy index is closed')
	}
	mut d := &st.data
	exists := d.id_map.contains(u64(term_id))
	if !is_upsert && exists {
		return errors.new_literal(err_duplicate_term, .conflict, 'duplicate term_id in fuzzy index')
	}
	if !exists && d.live_term_count >= d.max_terms {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy max_terms exceeded')
	}
	_ = ctext.view(raw_term) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in fuzzy term')
	}
	if raw_term == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term must not be empty')
	}
	mut ts := d.az.analyze(raw_term) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term produced zero analyzed tokens')
	}
	if ts.len() > 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy term must analyze to a single token')
	}
	tb := ts.term_bytes(0) or { return map_analyzer_err(err) }
	if tb.len == 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'analyzed fuzzy term is empty')
	}

	mut syms := []u32{cap: if d.unit == .bytes { 0 } else { tb.len }}
	span_cap := if tb.len < d.max_term_units { tb.len } else { d.max_term_units }
	mut g_spans := []SpanPair{cap: if d.unit == .graphemes { span_cap } else { 0 }}
	mut new_cluster_count := 0
	mut new_cluster_bytes := u64(0)
	mut unit_len := 0
	unsafe {
		syms.flags.set(.noslices)
		g_spans.flags.set(.noslices)
	}
	defer {
		unsafe {
			if syms.cap > 0 {
				syms.free()
			}
			if g_spans.cap > 0 {
				g_spans.free()
			}
		}
	}

	match d.unit {
		.bytes {
			unit_len = tb.len
			if unit_len > d.max_term_units {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term unit length exceeds max_term_units')
			}
		}
		.codepoints {
			unit_len = encode_codepoints_into(tb, d.max_term_units, mut syms)!
		}
		.graphemes {
			unit_len, new_cluster_count, new_cluster_bytes = encode_graphemes_spans_into(d,
				tb, d.max_term_units, mut g_spans)!
			// If churned dead clusters push total clusters over bucket capacity, compact
			// live clusters first and re-measure before deciding whether to reject.
			if d.clusters.len + new_cluster_count > d.cluster_max_entries {
				rebuild_live_clusters_locked(mut d)!
				unit_len, new_cluster_count, new_cluster_bytes = encode_graphemes_spans_into(d,
					tb, d.max_term_units, mut g_spans)!
				if d.clusters.len + new_cluster_count > d.cluster_max_entries {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'cluster table capacity exceeded')
				}
			}
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy unit kind is unset')
		}
	}

	mut old_slot := -1
	mut old_bytes := u64(0)
	if exists {
		old_slot = d.id_map.get(u64(term_id)) or { -1 }
		if old_slot >= 0 && d.slots[old_slot].live {
			old_bytes = slot_footprint_bytes(d.unit, d.slots[old_slot].byte_len, d.slots[old_slot].unit_len)
		}
	}
	mut add_bytes := slot_footprint_bytes(d.unit, tb.len, unit_len) + new_cluster_bytes
	mut base_used := if d.used_bytes >= old_bytes { d.used_bytes - old_bytes } else { u64(0) }
	mut aux_need := if d.aux_bytes > max_u64 - extra_aux_bytes {
		max_u64
	} else {
		d.aux_bytes + extra_aux_bytes
	}
	if d.unit == .graphemes && (base_used > max_u64 - add_bytes
		|| base_used + add_bytes > max_u64 - aux_need
		|| base_used + add_bytes + aux_need > d.memory_budget_bytes) {
		// Reclaim unused clusters from earlier removes/upserts before failing budget check.
		rebuild_live_clusters_locked(mut d)!
		unit_len, new_cluster_count, new_cluster_bytes = encode_graphemes_spans_into(d,
			tb, d.max_term_units, mut g_spans)!
		if d.clusters.len + new_cluster_count > d.cluster_max_entries {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'cluster table capacity exceeded')
		}
		add_bytes = slot_footprint_bytes(d.unit, tb.len, unit_len) + new_cluster_bytes
		base_used = if d.used_bytes >= old_bytes { d.used_bytes - old_bytes } else { u64(0) }
	}
	if base_used > max_u64 - add_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy memory usage overflow')
	}
	new_used := base_used + add_bytes
	if new_used > max_u64 - d.aux_bytes || new_used + d.aux_bytes > max_u64 - extra_aux_bytes
		|| new_used + d.aux_bytes + extra_aux_bytes > d.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy memory_budget_bytes exceeded')
	}

	// Reserve budget BEFORE mutating any index state (100% atomic on error).
	prev_used := d.used_bytes
	sync_active_lease_locked(mut d, new_used)!

	// Pre-register id_map entry for new terms BEFORE publishing a live slot so a map error
	// can never leave a searchable ghost slot.
	mut target_slot := old_slot
	mut popped_free := false
	if old_slot < 0 {
		if d.free_slots.len > 0 {
			target_slot = d.free_slots[d.free_slots.len - 1]
			popped_free = true
		} else {
			target_slot = d.slots.len
		}
		d.id_map.set(u64(term_id), target_slot) or {
			errors.destroy_error(err)
			sync_active_lease_locked(mut d, prev_used) or { errors.destroy_error(err) }
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fuzzy id_map capacity exceeded')
		}
	}

	// Commit grapheme clusters (preflight guarantees cluster_buckets fits without failure).
	if d.unit == .graphemes {
		commit_graphemes_locked(mut d, tb, g_spans, mut syms) or {
			if old_slot < 0 {
				_ = d.id_map.remove(u64(term_id))
			}
			sync_active_lease_locked(mut d, prev_used) or { errors.destroy_error(err) }
			return err
		}
		d.cluster_bytes += new_cluster_bytes
	}

	// Retire previous bytes on upsert.
	if old_slot >= 0 && d.slots[old_slot].live {
		d.dead_term_bytes += u64(d.slots[old_slot].byte_len) + u64(1)
		if d.unit != .bytes {
			d.dead_sym_bytes += u64(d.slots[old_slot].unit_len) * u64(4)
		}
	}

	byte_off := d.term_buf.len
	for b in tb {
		d.term_buf << b
	}
	d.term_buf << u8(0)
	mut sym_off := 0
	if d.unit != .bytes {
		sym_off = d.sym_buf.len
		for s in syms {
			d.sym_buf << s
		}
	}

	if old_slot >= 0 {
		d.slots[old_slot] = TermSlot{
			id:       term_id
			unit_len: unit_len
			byte_off: byte_off
			byte_len: tb.len
			sym_off:  sym_off
			live:     true
		}
	} else if popped_free {
		_ = d.free_slots.pop()
		d.slots[target_slot] = TermSlot{
			id:       term_id
			unit_len: unit_len
			byte_off: byte_off
			byte_len: tb.len
			sym_off:  sym_off
			live:     true
		}
		d.live_term_count++
	} else {
		d.slots << TermSlot{
			id:       term_id
			unit_len: unit_len
			byte_off: byte_off
			byte_len: tb.len
			sym_off:  sym_off
			live:     true
		}
		d.live_term_count++
	}

	maybe_compact_arenas_locked(mut d)
	st.rev++
	return target_slot
}

// Index is a ref-counted, mutex-protected exact top-k fuzzy term index with a single
// explicit UnitKind fixed at construction time. Use clone_handle() for concurrent threads
// and call destroy() on every handle.
pub struct Index {
mut:
	state       &FuzzyState = unsafe { nil }
	initialized bool
}

// new_index validates cfg and constructs an empty fuzzy.Index.
pub fn new_index(cfg IndexConfig) !Index {
	st := new_fuzzy_state(cfg)!
	return Index{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &Index) clone_handle() !Index {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	if st.closed {
		st.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'fuzzy index is closed')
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

// unit_kind returns the fixed edit-distance UnitKind (.unset if uninitialized).
pub fn (idx &Index) unit_kind() UnitKind {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.unit
}

// unicode_profile returns the pinned UnicodeProfile (.unset if uninitialized).
pub fn (idx &Index) unicode_profile() ctext.UnicodeProfile {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.profile
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the index's Analyzer.
pub fn (idx &Index) analyzer_fingerprint() u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.az_fp
}

// add strictly inserts (term_id, raw_term), failing atomically with err_duplicate_term
// if term_id already exists.
pub fn (mut idx Index) add(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	add_or_upsert_locked(mut st, term_id, raw_term, false)!
}

// upsert inserts or atomically replaces term_id, preserving previous state on error.
pub fn (mut idx Index) upsert(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	add_or_upsert_locked(mut st, term_id, raw_term, true)!
}

fn remove_slot_locked(mut st FuzzyState, term_id TermId) !int {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'fuzzy index is closed')
	}
	mut d := &st.data
	slot_idx := d.id_map.get(u64(term_id)) or { return -1 }
	if !d.slots[slot_idx].live {
		return -1
	}
	old_bytes := slot_footprint_bytes(d.unit, d.slots[slot_idx].byte_len, d.slots[slot_idx].unit_len)
	d.dead_term_bytes += u64(d.slots[slot_idx].byte_len) + u64(1)
	if d.unit != .bytes {
		d.dead_sym_bytes += u64(d.slots[slot_idx].unit_len) * u64(4)
	}
	d.slots[slot_idx] = TermSlot{}
	_ = d.id_map.remove(u64(term_id))
	d.free_slots << slot_idx
	d.live_term_count--
	next_used := if d.used_bytes >= old_bytes { d.used_bytes - old_bytes } else { u64(0) }
	sync_active_lease_locked(mut d, next_used)!
	maybe_compact_arenas_locked(mut d)
	st.rev++
	return slot_idx
}

// remove deletes term_id from the vocabulary, returning RemoveResult{ removed: true } if present.
pub fn (mut idx Index) remove(term_id TermId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	removed_slot := remove_slot_locked(mut st, term_id)!
	return RemoveResult{
		removed: removed_slot >= 0
	}
}

// contains reports whether term_id is currently indexed.
pub fn (idx &Index) contains(term_id TermId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || term_id == 0 {
		return false
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return st.data.id_map.contains(u64(term_id))
}

// term_count returns the number of live indexed terms.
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

// stats returns descriptive index counts, unit kind, revision, and memory usage.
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
	return IndexStats{
		term_count:         d.live_term_count
		unit_kind:          d.unit
		unicode_profile:    d.profile
		revision:           st.rev
		memory_used_bytes:  d.budget.used()
		memory_limit_bytes: d.memory_budget_bytes
	}
}

// search executes an exact dynamic-threshold top-k fuzzy scan over the vocabulary.
// Query is analyzed and compiled once; length lower-bound filtering and dynamic threshold
// tightening (<= worst.distance, preserving ties for deterministic tie-breaking) avoid
// unnecessary distance work without losing exactness.
pub fn (idx &Index) search(ctx &bctx.Context, raw_query string, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
	}
	opts.validate()!
	check_ctx(ctx)!
	_ = ctext.view(raw_query) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in fuzzy query')
	}
	if raw_query == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy query must not be empty')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'fuzzy index is closed')
	}
	return search_locked(&st.data, ctx, raw_query, opts, st.rev)
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx Index) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fuzzy index is uninitialized')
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
	free_fuzzy_state(mut st)
}
