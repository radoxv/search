module vector

import base.context as bctx
import base.errors
import codec
import collections.bitset
import kernels
import kernels.random
import math
import storage
import sync
import sync.stdatomic

fn make_flat_cfg(dim int, metric MetricKind, tie TieBreakPolicy, budget u64) FlatConfig {
	return FlatConfig{
		dim:                 dim
		metric:              metric
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           tie
		max_vectors:         128
		max_containers:      16
		memory_budget_bytes: budget
		checksum:            .crc32c
	}
}

fn make_hnsw_cfg(dim int, metric MetricKind, budget u64) HnswConfig {
	return HnswConfig{
		dim:                 dim
		metric:              metric
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   8
		ef_construction:     32
		max_levels:          8
		max_vectors:         128
		max_slots:           256
		max_containers:      16
		memory_budget_bytes: budget
		seed:                random.Seed{
			lo: u64(11)
			hi: u64(22)
		}
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
}

fn make_mem_store() !storage.Store {
	return storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             128
		max_wal_record_bytes:  65536
		max_wal_bytes:         262144
		max_keys:              64
		max_versions_per_key:  16
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       65536
		max_scan_rows:         64
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .truncate_corrupt_tail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})
}

fn test_metrics_and_normalization() ! {
	m_l2 := Metric{
		kind:      .l2
		fp_mode:   .strict
		zero_norm: .reject
	}
	m_l2sq := Metric{
		kind:      .l2_squared
		fp_mode:   .approx
		zero_norm: .reject
	}
	m_cos := Metric{
		kind:      .cosine
		fp_mode:   .strict
		zero_norm: .reject
	}
	m_cos_max := Metric{
		kind:      .cosine
		fp_mode:   .approx
		zero_norm: .max_distance
	}
	m_dot := Metric{
		kind:      .dot_product
		fp_mode:   .strict
		zero_norm: .reject
	}

	a := [3.0, 4.0]
	b := [0.0, 0.0]
	c := [1.0, 0.0]
	d := [0.0, 1.0]
	e := [-1.0, 0.0]
	f := [2.0, 3.0]
	defer {
		unsafe {
			a.free()
			b.free()
			c.free()
			d.free()
			e.free()
			f.free()
		}
	}

	assert math.abs(m_l2.distance(a, b)! - 5.0) < 1e-12
	assert math.abs(m_l2sq.distance(a, b)! - 25.0) < 1e-12
	assert math.abs(m_cos.distance(c, d)! - 1.0) < 1e-12
	assert math.abs(m_cos.distance(c, e)! - 2.0) < 1e-12
	assert math.abs(m_dot.distance(a, f)! - (-18.0)) < 1e-12

	// Zero-norm handling
	assert math.abs(m_cos_max.distance(c, b)! - 2.0) < 1e-12
	if _ := m_cos.distance(c, b) {
		assert false, 'expected zero-norm reject'
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}

	// Scaled L2 overflow/underflow safety
	big_a := [1e200, 0.0]
	big_b := [0.0, 0.0]
	tiny_a := [1e-200, 0.0]
	defer {
		unsafe {
			big_a.free()
			big_b.free()
			tiny_a.free()
		}
	}
	assert math.abs(m_l2.distance(big_a, big_b)! - 1e200) <= 1e186
	assert math.abs(m_l2.distance(tiny_a, big_b)! - 1e-200) <= 1e-214

	// NaN/Inf & dim mismatch
	nan_v := [math.nan(), 1.0]
	short_v := [1.0]
	defer {
		unsafe {
			nan_v.free()
			short_v.free()
		}
	}
	if _ := m_l2.distance(a, nan_v) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := m_l2.distance(a, short_v) {
		assert false
	} else {
		assert errors.code_of(err) == err_dim_mismatch
		errors.destroy_error(err)
	}

	// Invalid Metric configs
	bad_m1 := Metric{}
	if _ := bad_m1.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	bad_m2 := Metric{
		kind:      .l2
		fp_mode:   .strict
		zero_norm: .max_distance
	}
	if _ := bad_m2.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// normalize_into
	mut dst := [9.0, 9.0]
	defer {
		unsafe { dst.free() }
	}
	n0 := normalize_into(a, mut dst, .reject)!
	assert math.abs(n0 - 5.0) < 1e-12
	assert math.abs(dst[0] - 0.6) < 1e-12
	assert math.abs(dst[1] - 0.8) < 1e-12

	// Reject zero-norm without touching dst
	dst[0] = 7.0
	dst[1] = 8.0
	if _ := normalize_into(b, mut dst, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	assert dst[0] == 7.0 && dst[1] == 8.0

	nz := normalize_into(b, mut dst, .max_distance)!
	assert nz == 0.0
	assert dst[0] == 0.0 && dst[1] == 0.0
}

fn test_compare_neighbors_and_search_result() ! {
	a := Neighbor{
		id:       5
		distance: -0.0
	}
	b := Neighbor{
		id:       2
		distance: 0.0
	}
	assert compare_neighbors(a, b, .id_asc)! == 1
	assert compare_neighbors(a, b, .id_desc)! == -1
	assert compare_neighbors(a, a, .id_asc)! == 0

	arr := [b, a]
	defer {
		unsafe { arr.free() }
	}
	mut sr := new_search_result(arr, 10)!
	assert sr.is_valid()
	assert sr.len() == 2
	assert sr.visited_nodes() == 10
	assert sr.at(0)!.id == 2
	assert sr.neighbors_view().len == 2
	if _ := sr.at(2) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_found
		errors.destroy_error(err)
	}
	sr.destroy()
	sr.destroy()
	assert !sr.is_valid()
	assert sr.len() == 0
}

fn run_flat_filtered_check(ctx &bctx.Context, idx &FlatIndex, allow &bitset.Bitmap, q []f64) ! {
	mut fres := idx.nearest_filtered(ctx, q, 2, allow)!
	assert fres.len() == 2
	assert fres.at(0)!.id == 2
	assert fres.at(1)!.id == 5
	fres.destroy()
}

fn populate_two_five(mut allow bitset.Bitmap) ! {
	_ = allow.add(2)!
	_ = allow.add(5)!
}

fn test_flat_index_crud_two_phase_filter_and_codec() ! {
	ctx := bctx.background()
	mut idx := new_flat_index(make_flat_cfg(2, .l2, .id_asc, 65536))!
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	v3 := [3.0, 4.0]
	v4 := [0.1, 0.1]
	q := [0.0, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
			v3.free()
			v4.free()
			q.free()
		}
	}

	idx.add(5, v1)!
	idx.add(2, v2)!
	idx.add(1, v4)!
	assert idx.len() == 3
	assert idx.dim() == 2
	assert idx.contains(5)
	assert !idx.contains(99)

	// Duplicate add atomic
	if _ := idx.add(5, v3) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		errors.destroy_error(err)
	}
	mut got := [0.0, 0.0]
	defer {
		unsafe { got.free() }
	}
	idx.get_vector_into(5, mut got)!
	assert got[0] == 1.0 && got[1] == 0.0

	// Two-phase prepare + abort leaves state unchanged
	mut p_abort := idx.prepare_add(9, v3)!
	assert p_abort.is_valid()
	idx.abort_prepared(mut p_abort)
	idx.abort_prepared(mut p_abort)
	assert !p_abort.is_valid()
	assert !idx.contains(9)
	assert idx.len() == 3

	// Two-phase prepare_upsert + commit_prepared
	mut p_up := idx.prepare_upsert(1, v3)!
	idx.commit_prepared(mut p_up)!
	idx.get_vector_into(1, mut got)!
	assert got[0] == 3.0 && got[1] == 4.0

	// Filtered search + nearest_into
	mut allow := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 8
	})!
	populate_two_five(mut allow)!
	run_flat_filtered_check(&ctx, &idx, &allow, q)!
	allow.destroy()

	// Uninitialized bitmap rejected
	empty_bm := bitset.Bitmap{}
	if mut r := idx.nearest_filtered(&ctx, q, 2, &empty_bm) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	mut dst_n := []Neighbor{len: 2, cap: 2}
	defer {
		unsafe { dst_n.free() }
	}
	written := idx.nearest_into(&ctx, q, mut dst_n)!
	assert written == 2
	assert dst_n[0].id == 2 && dst_n[1].id == 5

	// Remove (swap-remove)
	rm := idx.remove(2)!
	assert rm.removed
	assert !idx.contains(2)
	assert idx.len() == 2
	rm2 := idx.remove(2)!
	assert !rm2.removed

	// Storage round-trip + corruption
	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`f`), `l`, `a`, `t`]
	defer {
		unsafe { key.free() }
	}
	ts := idx.save_to_store(&ctx, mut st, key, .memory_only)!
	assert ts > 0
	mut idx2 := load_flat_from_store(&ctx, mut st, key, make_flat_cfg(2, .l2, .id_asc, 65536))!
	assert idx2.len() == 2
	assert idx2.contains(5) && idx2.contains(1)
	idx2.destroy()

	mut raw := idx.encode_bytes()!
	raw[raw.len - 1] ^= u8(0xff)
	if mut bad := decode_flat_bytes(raw, make_flat_cfg(2, .l2, .id_asc, 65536)) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	unsafe { raw.free() }

	// Close idempotency
	idx.close()!
	idx.close()!
	if _ := idx.add(10, v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
	idx.destroy()
}

fn test_hnsw_tombstones_readd_entry_delete_compact_and_codec() ! {
	ctx := bctx.background()
	mut cfg := make_hnsw_cfg(4, .l2, 262144)
	mut idx := new_hnsw_index(cfg)!

	mut rng := random.seeded(random.seed_from_u64(99), .pcg32_v1)!
	mut vec := []f64{len: 4, cap: 4}
	defer {
		unsafe { vec.free() }
	}
	for id := u32(1); id <= 40; id++ {
		for d in 0 .. 4 {
			vec[d] = rng.uniform_f64(-1.0, 1.0)!
		}
		idx.add(id, vec)!
	}
	assert idx.len() == 40

	// Delete entry-point (and 19 others -> 20 tombstones)
	for id := u32(1); id <= 20; id++ {
		rm := idx.remove(id)!
		assert rm.removed
	}
	assert idx.len() == 20
	assert idx.tombstone_count() == 20

	// Re-add previously deleted id = 5 into fresh physical slot
	readd_v := [0.25, 0.25, 0.25, 0.25]
	defer {
		unsafe { readd_v.free() }
	}
	idx.add(5, readd_v)!
	assert idx.contains(5)
	assert idx.len() == 21
	mut got := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { got.free() }
	}
	idx.get_vector_into(5, mut got)!
	assert got[0] == 0.25

	// Search still finds re-added 5 cleanly
	mut res := idx.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert res.len() == 5
	assert res.at(0)!.id == 5
	res.destroy()

	// Canceled context on compact leaves graph untouched
	mut bg := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel(mut bg, bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	})!
	cancel.cancel()
	if _ := idx.compact(&cctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	cancel.close()
	cctx.destroy()
	assert idx.tombstone_count() == 20

	// Compact reclaims 20 tombstones
	reclaimed := idx.compact(&ctx)!
	assert reclaimed == 20
	assert idx.tombstone_count() == 0
	assert idx.len() == 21
	assert idx.contains(5)

	// Storage round-trip + corrupt SHNS
	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`h`), `n`, `s`, `w`]
	defer {
		unsafe { key.free() }
	}
	_ = idx.save_to_store(&ctx, mut st, key, .memory_only)!
	mut idx2 := load_hnsw_from_store(&ctx, mut st, key, cfg)!
	mut res2 := idx2.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert res2.at(0)!.id == 5
	res2.destroy()
	idx2.destroy()

	mut raw := idx.encode_bytes()!
	raw[20] ^= u8(0x01)
	if mut bad := decode_hnsw_bytes(raw, cfg) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	unsafe { raw.free() }

	// All-tombstoned search returns empty
	for id := u32(1); id <= 40; id++ {
		_ = idx.remove(id)!
	}
	assert idx.len() == 0
	mut empty_res := idx.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert empty_res.len() == 0
	empty_res.destroy()
	idx.destroy()
}

fn hnsw_worker_write(h_in HnswIndex, start_id u32, count u32) {
	mut h := h_in
	defer {
		h.destroy()
	}
	mut v := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { v.free() }
	}
	for i := u32(0); i < count; i++ {
		id := start_id + i
		v[0] = f64(id) * 0.1
		v[1] = f64(id % 7) * 0.2
		v[2] = 0.5
		v[3] = 1.0
		h.upsert(id, v) or { errors.destroy_error(err) }
	}
}

fn hnsw_worker_read(h_in HnswIndex, iters int) {
	mut h := h_in
	defer {
		h.destroy()
	}
	ctx := bctx.background()
	q := [1.0, 0.5, 0.5, 1.0]
	defer {
		unsafe { q.free() }
	}
	for _ in 0 .. iters {
		if mut r := h.nearest(&ctx, q, 4, HnswSearchOptions{ ef_search: 16 }) {
			r.destroy()
		} else {
			errors.destroy_error(err)
		}
		_ = h.stats()
	}
}

fn hnsw_worker_close(h_in HnswIndex) {
	mut h := h_in
	defer {
		h.destroy()
	}
	h.close() or { errors.destroy_error(err) }
}

fn run_hnsw_tsan_workers(w1 HnswIndex, w2 HnswIndex, r1 HnswIndex, r2 HnswIndex) {
	t1 := spawn hnsw_worker_write(w1, 10, 30)
	t2 := spawn hnsw_worker_write(w2, 100, 30)
	t3 := spawn hnsw_worker_read(r1, 40)
	t4 := spawn hnsw_worker_read(r2, 40)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn run_hnsw_tsan_close_race(wc HnswIndex, rr HnswIndex, ww HnswIndex) {
	tc := spawn hnsw_worker_close(wc)
	tr := spawn hnsw_worker_read(rr, 25)
	tw := spawn hnsw_worker_write(ww, 200, 20)
	tc.wait()
	tr.wait()
	tw.wait()
}

fn test_hnsw_multithreaded_tsan_concurrency_and_close_race() ! {
	mut idx := new_hnsw_index(make_hnsw_cfg(4, .l2, 1048576))!
	seed_v := [0.1, 0.2, 0.3, 0.4]
	defer {
		unsafe { seed_v.free() }
	}
	idx.add(1, seed_v)!

	w1 := idx.clone_handle()!
	w2 := idx.clone_handle()!
	r1 := idx.clone_handle()!
	r2 := idx.clone_handle()!
	run_hnsw_tsan_workers(w1, w2, r1, r2)

	assert idx.len() == 61

	// Concurrent close() race with readers/writers
	wc := idx.clone_handle()!
	rr := idx.clone_handle()!
	ww := idx.clone_handle()!
	run_hnsw_tsan_close_race(wc, rr, ww)

	// All cloned handles now observe closed state
	ctx := bctx.background()
	if mut res := idx.nearest(&ctx, seed_v, 1, HnswSearchOptions{ ef_search: 4 }) {
		res.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
	idx.destroy()
}

fn test_flat_index_single_aggregate_lease_past_65536() ! {
	mut cfg := make_flat_cfg(1, .l2, .id_asc, 16 * 1024 * 1024)
	cfg = FlatConfig{
		...cfg
		max_vectors: 70000
	}
	mut idx := new_flat_index(cfg)!
	defer {
		idx.destroy()
	}
	mut v := [0.0]
	defer {
		unsafe { v.free() }
	}
	for i in 0 .. 66000 {
		v[0] = f64(i)
		idx.add(VectorId(i + 1), v)!
	}
	assert idx.len() == 66000
	assert idx.state.budget.active_leases() == 1
	assert idx.stats().memory_used_bytes == u64(66000) * flat_entry_bytes(1)

	for i in 0 .. 1000 {
		rm := idx.remove(VectorId(i + 1))!
		assert rm.removed
	}
	assert idx.len() == 65000
	assert idx.state.budget.active_leases() == 1
	assert idx.stats().memory_used_bytes == u64(65000) * flat_entry_bytes(1)
}

fn run_all_tombstoned_case(ctx &bctx.Context, max_lvls int) ! {
	mut cfg := make_hnsw_cfg(2, .l2, 262144)
	cfg = HnswConfig{
		...cfg
		max_levels: max_lvls
	}
	mut idx := new_hnsw_index(cfg)!
	defer {
		idx.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [2.0, 0.0]
	v3 := [3.0, 0.0]
	q := [2.5, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
			v3.free()
			q.free()
		}
	}
	idx.add(1, v1)!
	rm := idx.remove(1)!
	assert rm.removed
	assert idx.len() == 0

	idx.add(2, v2)!
	idx.add(3, v3)!
	mut res := idx.nearest(ctx, q, 2, HnswSearchOptions{ ef_search: 8 })!
	defer {
		res.destroy()
	}
	assert res.len() == 2
	id0 := res.at(0)!.id
	id1 := res.at(1)!.id
	assert (id0 == 2 && id1 == 3) || (id0 == 3 && id1 == 2)
}

fn test_hnsw_all_tombstoned_and_single_node_upsert() ! {
	ctx := bctx.background()
	for max_lvls in [1, 8] {
		run_all_tombstoned_case(&ctx, max_lvls)!
	}

	mut s_idx := new_hnsw_index(make_hnsw_cfg(2, .l2, 262144))!
	defer {
		s_idx.destroy()
	}
	v_init := [0.0, 0.0]
	v_new := [5.0, 5.0]
	defer {
		unsafe {
			v_init.free()
			v_new.free()
		}
	}
	s_idx.add(1, v_init)!
	s_idx.upsert(1, v_new)!
	mut s_res := s_idx.nearest(&ctx, v_new, 1, HnswSearchOptions{ ef_search: 4 })!
	defer {
		s_res.destroy()
	}
	assert s_res.len() == 1
	assert s_res.at(0)!.id == 1
	assert math.abs(s_res.at(0)!.distance) < 1e-12
}

fn test_flat_roaring_container_preflight_atomic() ! {
	mut cfg := make_flat_cfg(2, .l2, .id_asc, 65536)
	cfg = FlatConfig{
		...cfg
		max_containers: 1
	}
	mut idx := new_flat_index(cfg)!
	defer {
		idx.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [2.0, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	idx.add(1, v1)!
	if mut p := idx.prepare_add(70000, v2) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := idx.add(70000, v2) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert idx.len() == 1
	assert !idx.contains(70000)
}

fn test_hnsw_distance_overflow_commit_atomic() ! {
	ctx := bctx.background()
	v1 := [0.0, 0.0]
	v_huge := [1e200, 1e200]
	defer {
		unsafe {
			v1.free()
			v_huge.free()
		}
	}
	modes := [kernels.FpMode.strict, .approx]!
	for mode in modes {
		mut idx := new_hnsw_index(HnswConfig{
			...make_hnsw_cfg(2, .l2_squared, 262144)
			fp_mode: mode
		})!
		defer {
			idx.destroy()
		}
		idx.add(1, v1)!
		used_before := idx.stats().memory_used_bytes
		if _ := idx.add(2, v_huge) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		assert idx.len() == 1
		assert !idx.contains(2)
		assert idx.stats().total_slots == 1
		assert idx.stats().memory_used_bytes == used_before
		if mut r := idx.nearest(&ctx, v_huge, 1, HnswSearchOptions{ ef_search: 4 }) {
			r.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
	}
}

fn rewrap_corrupt_payload(payload []u8) ![]u8 {
	return wrap_payload_in_frame(payload)
}

fn test_codec_structural_and_norm_validation() ! {
	// 1. SHNS payload where layer-1 edge points to a level-0 neighbor (CRC32C-valid).
	cfg_h := make_hnsw_cfg(2, .l2, 262144)
	mut p_edge := []u8{len: 36 + 2 * (9 + 16) + 3 * 4 + 4, cap: 128}
	defer {
		unsafe { p_edge.free() }
	}
	p_edge[0] = hnsw_magic[0]
	p_edge[1] = hnsw_magic[1]
	p_edge[2] = hnsw_magic[2]
	p_edge[3] = hnsw_magic[3]
	put_u16_le(mut p_edge, 4, vector_format_version)
	put_u32_le(mut p_edge, 6, u32(cfg_h.dim))
	p_edge[10] = u8(cfg_h.metric)
	p_edge[11] = u8(cfg_h.fp_mode)
	p_edge[12] = u8(cfg_h.normalize)
	p_edge[13] = u8(cfg_h.zero_norm)
	p_edge[14] = u8(cfg_h.tie_break)
	p_edge[15] = u8(cfg_h.neighbor_select)
	put_u32_le(mut p_edge, 16, u32(cfg_h.m))
	put_u32_le(mut p_edge, 20, u32(cfg_h.max_levels))
	put_u32_le(mut p_edge, 24, 2) // total_slots = 2
	put_i32_le(mut p_edge, 28, 0) // entry_slot = 0
	put_i32_le(mut p_edge, 32, 1) // max_level = 1
	mut pos := 36
	// Slot 0: id=1, tomb=0, lvl=1, vec=[0,0], l0: deg=0, l1: deg=1, nb=1 (level-0!)
	put_u32_le(mut p_edge, pos, 1)
	pos += 4
	p_edge[pos] = 0
	pos++
	put_i32_le(mut p_edge, pos, 1)
	pos += 4
	pos += 16 // vec [0.0, 0.0]
	put_u32_le(mut p_edge, pos, 0) // l0 deg=0
	pos += 4
	put_u32_le(mut p_edge, pos, 1) // l1 deg=1
	pos += 4
	put_u32_le(mut p_edge, pos, 1) // nb=1 (which is lvl=0!)
	pos += 4
	// Slot 1: id=2, tomb=0, lvl=0, vec=[1,0], l0: deg=0
	put_u32_le(mut p_edge, pos, 2)
	pos += 4
	p_edge[pos] = 0
	pos++
	put_i32_le(mut p_edge, pos, 0)
	pos += 4
	put_u64_le(mut p_edge, pos, math.f64_bits(1.0))
	pos += 16
	put_u32_le(mut p_edge, pos, 0) // l0 deg=0
	pos += 4
	assert pos == p_edge.len

	frame_edge := rewrap_corrupt_payload(p_edge)!
	defer {
		unsafe { frame_edge.free() }
	}
	if mut bad := decode_hnsw_bytes(frame_edge, cfg_h) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 2. SHNS payload where entry_slot level != max_level (CRC32C-valid).
	mut p_entry := p_edge.clone()
	defer {
		unsafe { p_entry.free() }
	}
	// Fix slot 0 l1 deg=0 (4 bytes shorter) or simpler: set entry_slot = 1 (lvl=0) while max_level = 1 and fix nb=0
	put_i32_le(mut p_entry, 28, 1) // entry_slot = 1 (lvl=0 != max_level=1)
	put_u32_le(mut p_entry, 36 + 9 + 16 + 8, 0) // l1 nb=0 (valid level 1)
	frame_entry := rewrap_corrupt_payload(p_entry)!
	defer {
		unsafe { frame_entry.free() }
	}
	if mut bad := decode_hnsw_bytes(frame_entry, cfg_h) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 3. SVFL & SHNS non-unit vector under .l2_normalize (CRC32C-valid).
	mut cfg_fn := make_flat_cfg(2, .cosine, .id_asc, 65536)
	cfg_fn = FlatConfig{
		...cfg_fn
		normalize: .l2_normalize
	}
	mut f_norm := new_flat_index(cfg_fn)!
	v_unit := [1.0, 0.0]
	defer {
		unsafe { v_unit.free() }
	}
	f_norm.add(1, v_unit)!
	raw_f := f_norm.encode_bytes()!
	f_norm.destroy()
	defer {
		unsafe { raw_f.free() }
	}
	fr_f, _ := codec.decode_frame(raw_f, .crc32c, vector_codec_limits(u64(raw_f.len)))!
	mut mut_f := []u8{len: fr_f.payload.len, cap: fr_f.payload.len}
	defer {
		unsafe { mut_f.free() }
	}
	for i in 0 .. fr_f.payload.len {
		mut_f[i] = fr_f.payload[i]
	}
	put_u64_le(mut mut_f, 19 + 4, math.f64_bits(5.0)) // norm = 5.0 != 1.0
	bad_f := rewrap_corrupt_payload(mut_f)!
	defer {
		unsafe { bad_f.free() }
	}
	if mut bf := decode_flat_bytes(bad_f, cfg_fn) {
		bf.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	mut cfg_hn := make_hnsw_cfg(2, .cosine, 262144)
	cfg_hn = HnswConfig{
		...cfg_hn
		normalize: .l2_normalize
	}
	mut h_norm := new_hnsw_index(cfg_hn)!
	h_norm.add(1, v_unit)!
	raw_h := h_norm.encode_bytes()!
	h_norm.destroy()
	defer {
		unsafe { raw_h.free() }
	}
	fr_h, _ := codec.decode_frame(raw_h, .crc32c, vector_codec_limits(u64(raw_h.len)))!
	mut mut_h := []u8{len: fr_h.payload.len, cap: fr_h.payload.len}
	defer {
		unsafe { mut_h.free() }
	}
	for i in 0 .. fr_h.payload.len {
		mut_h[i] = fr_h.payload[i]
	}
	put_u64_le(mut mut_h, 36 + 9, math.f64_bits(5.0)) // norm = 5.0 != 1.0
	bad_h := rewrap_corrupt_payload(mut_h)!
	defer {
		unsafe { bad_h.free() }
	}
	if mut bh := decode_hnsw_bytes(bad_h, cfg_hn) {
		bh.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
}

fn test_closed_hnsw_clone_handle_and_max_u32_id() ! {
	ctx := bctx.background()
	cfg_h := make_hnsw_cfg(2, .l2, 262144)
	mut h := new_hnsw_index(cfg_h)!
	defer {
		h.destroy()
	}
	v_hi := [3.0, 4.0]
	defer {
		unsafe { v_hi.free() }
	}
	max_id := VectorId(max_u32)
	h.add(max_id, v_hi)!
	assert h.contains(max_id)
	mut res_h := h.nearest(&ctx, v_hi, 1, HnswSearchOptions{ ef_search: 4 })!
	assert res_h.len() == 1 && res_h.at(0)!.id == max_id
	res_h.destroy()

	raw_h := h.encode_bytes()!
	defer {
		unsafe { raw_h.free() }
	}
	mut h2 := decode_hnsw_bytes(raw_h, cfg_h)!
	defer {
		h2.destroy()
	}
	assert h2.contains(max_id)
	rm_h := h2.remove(max_id)!
	assert rm_h.removed && !h2.contains(max_id)

	// Closing HnswIndex must reject subsequent clone_handle() with err_closed.
	h.close()!
	if mut cl := h.clone_handle() {
		cl.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}

	// FlatIndex max_u32 boundary.
	cfg_f := make_flat_cfg(2, .l2, .id_asc, 65536)
	mut f := new_flat_index(cfg_f)!
	defer {
		f.destroy()
	}
	f.add(max_id, v_hi)!
	mut res_f := f.nearest(&ctx, v_hi, 1)!
	assert res_f.len() == 1 && res_f.at(0)!.id == max_id
	res_f.destroy()
	rm_f := f.remove(max_id)!
	assert rm_f.removed && !f.contains(max_id)
}

fn vec_test_bm_add(mut bm bitset.Bitmap, id u32) {
	if _ := bm.add(id) {
	} else {
		errors.destroy_error(err)
	}
}

fn assert_hnsw_distance_bits(h &HnswIndex, cfg HnswConfig, query []f64) ! {
	ctx := bctx.background()
	mut q := []f64{len: cfg.dim}
	mut stored := []f64{len: cfg.dim}
	defer {
		unsafe {
			q.free()
			stored.free()
		}
	}
	if cfg.normalize == .l2_normalize {
		_ = normalize_into(query, mut q, cfg.zero_norm)!
	} else {
		copy(mut q, query)
	}
	metric := Metric{
		kind:      cfg.metric
		fp_mode:   cfg.fp_mode
		zero_norm: cfg.zero_norm
	}
	mut r := h.nearest(&ctx, query, h.len(), HnswSearchOptions{ ef_search: 64 })!
	defer {
		r.destroy()
	}
	assert r.len() == h.len()
	for hit in r.neighbors_view() {
		h.get_vector_into(hit.id, mut stored)!
		expected := metric.distance(q, stored)!
		assert math.f64_bits(hit.distance) == math.f64_bits(expected)
	}
}

fn test_hnsw_cached_distances_match_metric_bits_after_upsert_compact_and_decode() ! {
	ctx := bctx.background()
	query := [0.3, -0.7, 0.2, 1.0, -0.4, 0.1, 0.2, -1.1, 0.6]
	zero := []f64{len: query.len}
	defer {
		unsafe {
			query.free()
			zero.free()
		}
	}
	configs := [
		HnswConfig{
			...make_hnsw_cfg(query.len, .cosine, 262144)
			normalize: .l2_normalize
		},
		HnswConfig{
			...make_hnsw_cfg(query.len, .cosine, 262144)
			fp_mode:   .approx
			zero_norm: .max_distance
		},
		HnswConfig{
			...make_hnsw_cfg(query.len, .l2_squared, 262144)
			fp_mode: .approx
		},
	]!
	for cfg in configs {
		mut h := new_hnsw_index(cfg)!
		defer {
			h.destroy()
		}
		mut v := []f64{len: cfg.dim}
		defer {
			unsafe { v.free() }
		}
		for i in 0 .. 24 {
			for j in 0 .. v.len {
				v[j] = f64((i * 29 + j * 13 + i * j) % 67 - 33) / 17.0
			}
			h.add(VectorId(i + 1), v)!
		}
		h.upsert(3, query)!
		if cfg.zero_norm == .max_distance {
			h.upsert(4, zero)!
		}
		assert_hnsw_distance_bits(&h, cfg, query)!
		_ = h.remove(1)!
		assert h.compact(&ctx)! >= 2
		assert_hnsw_distance_bits(&h, cfg, query)!
		raw := h.encode_bytes()!
		defer {
			unsafe { raw.free() }
		}
		mut decoded := decode_hnsw_bytes(raw, cfg)!
		defer {
			decoded.destroy()
		}
		assert_hnsw_distance_bits(&decoded, cfg, query)!
		if cfg.zero_norm == .max_distance {
			assert_hnsw_distance_bits(&decoded, cfg, zero)!
		}
	}
}

fn test_hnsw_raw_cosine_overflow_is_rejected_only_when_evaluated() ! {
	ctx := bctx.background()
	cfg := HnswConfig{
		...make_hnsw_cfg(2, .cosine, 262144)
		zero_norm: .max_distance
	}
	large := [1.5e308, 1.5e308]
	zero := [0.0, 0.0]
	defer {
		unsafe {
			large.free()
			zero.free()
		}
	}
	mut h := new_hnsw_index(cfg)!
	defer {
		h.destroy()
	}
	opts := HnswSearchOptions{ ef_search: 4 }
	mut empty := h.nearest(&ctx, large, 1, opts)!
	assert empty.len() == 0
	empty.destroy()
	h.add(1, large)!
	raw := h.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut decoded := decode_hnsw_bytes(raw, cfg)!
	defer {
		decoded.destroy()
	}
	if mut r := decoded.nearest(&ctx, zero, 1, opts) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn hnsw_graph_reader(handle HnswIndex, mut gate &sync.Mutex, query []f64, expected []Neighbor, visited int) {
	mut h := handle
	gate.lock()
	gate.unlock()
	ctx := bctx.background()
	opts := HnswSearchOptions{ ef_search: 64 }
	for _ in 0 .. 24 {
		mut r := h.nearest(&ctx, query, expected.len, opts) or {
			errors.destroy_error(err)
			assert false
			break
		}
		assert r.plan_used() == .hnsw_graph
		assert r.visited_nodes() == visited
		actual := r.neighbors_view()
		assert actual.len == expected.len
		for i, hit in actual {
			assert hit.id == expected[i].id
			assert math.f64_bits(hit.distance) == math.f64_bits(expected[i].distance)
		}
		r.destroy()
	}
	h.destroy()
}

fn run_hnsw_graph_readers(h &HnswIndex, query []f64, hits []Neighbor, visited int) {
	mut gate := sync.new_mutex()
	defer {
		gate.destroy()
		unsafe { free(gate) }
	}
	reader_count := 8
	mut readers := []thread{cap: reader_count}
	defer {
		unsafe { readers.free() }
	}
	gate.lock()
	for _ in 0 .. reader_count {
		reader := h.clone_handle() or { panic(err) }
		readers << spawn hnsw_graph_reader(reader, mut gate, query, hits, visited)
	}
	gate.unlock()
	readers.wait()
}

fn test_hnsw_concurrent_graph_readers_preserve_order_scores_and_visited_count() ! {
	ctx := bctx.background()
	cfg := HnswConfig{
		...make_hnsw_cfg(33, .cosine, 262144)
		fp_mode: .approx
	}
	mut h := new_hnsw_index(cfg)!
	defer {
		h.destroy()
	}
	mut v := []f64{len: cfg.dim}
	defer {
		unsafe { v.free() }
	}
	for i in 0 .. 96 {
		for j in 0 .. v.len {
			v[j] = f64((i * 17 + j * 13 + i * j) % 71 - 35) / 19.0
		}
		h.add(VectorId(i + 1), v)!
	}
	mut expected := h.nearest(&ctx, v, 8, HnswSearchOptions{ ef_search: 64 })!
	defer {
		expected.destroy()
	}
	run_hnsw_graph_readers(&h, v, expected.neighbors_view(), expected.visited_nodes())
}

fn test_hnsw_concurrent_first_reads_after_slab_growth() ! {
	ctx := bctx.background()
	cfg := make_hnsw_cfg(33, .cosine, 262144)
	mut h := new_hnsw_index(cfg)!
	defer {
		h.destroy()
	}
	mut flat := new_flat_index(make_flat_cfg(cfg.dim, cfg.metric, cfg.tie_break, 262144))!
	defer {
		flat.destroy()
	}
	mut v := []f64{len: cfg.dim}
	defer {
		unsafe { v.free() }
	}
	for i in 0 .. 17 {
		for j in 0 .. v.len {
			v[j] = f64((i * 17 + j * 13 + i * j) % 71 - 35) / 19.0
		}
		h.add(VectorId(i + 1), v)!
		flat.add(VectorId(i + 1), v)!
		if i == 0 || i == 16 {
			// The oracle must not query HNSW before the first readers touch the new slab.
			mut expected := flat.nearest(&ctx, v, i + 1)!
			defer {
				expected.destroy()
			}
			run_hnsw_graph_readers(&h, v, expected.neighbors_view(), i + 1)
		}
	}
}

fn test_flat_batched_nearest_bit_exact_and_prevalidation() ! {
	ctx := bctx.background()
	// Pre-validation MUST reject NaN/Inf, dim mismatch, and zero-norm BEFORE empty short-circuit!
	empty_cos := FlatConfig{
		dim:                 4
		metric:              .cosine
		fp_mode:             .approx
		normalize:           .l2_normalize
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         16
		max_containers:      8
		memory_budget_bytes: 65536
		checksum:            .crc32c
	}
	mut ef := new_flat_index(empty_cos)!
	defer {
		ef.destroy()
	}
	q_nan := [1.0, 0.0, 0.0, 0.0, math.nan(), 1.0, 0.0, 0.0]
	q_zero := [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	q_bad_dim := [1.0, 2.0, 3.0]
	q_valid := [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
	defer {
		unsafe {
			q_nan.free()
			q_zero.free()
			q_bad_dim.free()
			q_valid.free()
		}
	}
	if mut r := ef.nearest_batch(&ctx, q_nan, 2, 3) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if mut r := ef.nearest_batch(&ctx, q_zero, 2, 3) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	// Parity check (m1): raw cosine + .reject must ALSO reject zero query on empty index via single nearest()!
	mut ef_raw := new_flat_index(FlatConfig{
		...empty_cos
		normalize: .raw
	})!
	defer {
		ef_raw.destroy()
	}
	q_zero_single := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { q_zero_single.free() }
	}
	if mut rs0 := ef_raw.nearest(&ctx, q_zero_single, 3) {
		rs0.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	if mut rb0 := ef_raw.nearest_batch(&ctx, q_zero, 2, 3) {
		rb0.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	if mut r := ef.nearest_batch(&ctx, q_bad_dim, 1, 3) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dim_mismatch
		errors.destroy_error(err)
	}
	mut empty_res := ef.nearest_batch(&ctx, q_valid, 2, 3)!
	assert empty_res.is_valid() && empty_res.query_count() == 2
	assert empty_res.len_at(0)! == 0 && empty_res.len_at(1)! == 0
	empty_res.destroy()
	empty_res.destroy()

	// Also reject NaN BEFORE empty filter bitmap short-circuit on non-empty index!
	v_one := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { v_one.free() }
	}
	ef.add(1, v_one)!
	mut empty_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	defer {
		empty_bm.destroy()
	}
	if mut r := ef.nearest_batch_filtered(&ctx, q_nan, 2, 3, &empty_bm) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Bit-exact parity across ALL 4 metrics, both FpModes, both TieBreakPolicies, filtered & unfiltered.
	metrics := [MetricKind.l2_squared, .l2, .cosine, .dot_product]
	fps := [kernels.FpMode.strict, .approx]
	ties := [TieBreakPolicy.id_asc, .id_desc]
	defer {
		unsafe {
			(&array(&metrics)).free()
			(&array(&fps)).free()
			(&array(&ties)).free()
		}
	}
	dim := 8
	n_vecs := 48
	n_q := 10
	mut rng := random.seeded(random.seed_from_u64(0xac64_0001), .pcg32_v1)!
	mut db := []f64{len: n_vecs * dim, cap: n_vecs * dim}
	mut qs := []f64{len: n_q * dim, cap: n_q * dim}
	defer {
		unsafe {
			db.free()
			qs.free()
		}
	}
	for i in 0 .. n_vecs * dim {
		db[i] = rng.uniform_f64(-2.0, 2.0)!
	}
	for i in 0 .. n_q * dim {
		qs[i] = rng.uniform_f64(-2.0, 2.0)!
	}
	mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	defer {
		allow.destroy()
	}
	for id := 2; id <= n_vecs; id += 3 {
		vec_test_bm_add(mut allow, u32(id))
	}

	for m in metrics {
		for fp in fps {
			for tie in ties {
				norm := if m == .cosine {
					NormalizeInputPolicy.l2_normalize
				} else {
					NormalizeInputPolicy.raw
				}
				mut idx := new_flat_index(FlatConfig{
					dim:                 dim
					metric:              m
					fp_mode:             fp
					normalize:           norm
					zero_norm:           .reject
					tie_break:           tie
					max_vectors:         n_vecs + 8
					max_containers:      8
					memory_budget_bytes: 524288
					checksum:            .crc32c
				})!
				for i in 0 .. n_vecs {
					idx.add(VectorId(i + 1), unsafe { db[i * dim..(i + 1) * dim] })!
				}
				mut br := idx.nearest_batch(&ctx, qs, n_q, 6)!
				mut bfr := idx.nearest_batch_filtered(&ctx, qs, n_q, 6, &allow)!
				for qi in 0 .. n_q {
					qslice := unsafe { qs[qi * dim..(qi + 1) * dim] }
					mut sr := idx.nearest(&ctx, qslice, 6)!
					mut sfr := idx.nearest_filtered(&ctx, qslice, 6, &allow)!
					bv := br.neighbors_view_at(qi)!
					sv := sr.neighbors_view()
					assert bv.len == sv.len
					for r in 0 .. sv.len {
						assert bv[r].id == sv[r].id
						assert math.f64_bits(bv[r].distance) == math.f64_bits(sv[r].distance)
					}
					bfv := bfr.neighbors_view_at(qi)!
					sfv := sfr.neighbors_view()
					assert bfv.len == sfv.len
					for r in 0 .. sfv.len {
						assert bfv[r].id == sfv[r].id
						assert math.f64_bits(bfv[r].distance) == math.f64_bits(sfv[r].distance)
					}
					sr.destroy()
					sfr.destroy()
				}
				br.destroy()
				bfr.destroy()
				idx.destroy()
			}
		}
	}
}

struct HnswAdaptiveWorkerArgs {
	hnsw   HnswIndex
	dim    int
	errors &i64
}

fn hnsw_adaptive_worker(args HnswAdaptiveWorkerArgs) {
	mut h := args.hnsw
	ctx := bctx.background()
	mut bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 }) or {
		errors.destroy_error(err)
		_ = stdatomic.add_i64(args.errors, 1)
		h.destroy()
		return
	}
	for id := 1; id <= 15; id++ {
		vec_test_bm_add(mut bm, u32(id))
	}
	q := [0.5, 0.5, 0.5, 0.5]
	for _ in 0 .. 15 {
		mut res := h.nearest_filtered(&ctx, q, 5, &bm, HnswSearchOptions{
			ef_search:   16
			filter_plan: .adaptive
		}) or {
			errors.destroy_error(err)
			_ = stdatomic.add_i64(args.errors, 1)
			continue
		}
		if res.len() != 5 || res.plan_used() != .exact_flat {
			_ = stdatomic.add_i64(args.errors, 1)
		}
		res.destroy()
	}
	unsafe { q.free() }
	bm.destroy()
	h.destroy()
}

struct HnswAdaptiveTsanBox {
mut:
	errors i64
}

fn run_hnsw_adaptive_workers(a1 HnswAdaptiveWorkerArgs, a2 HnswAdaptiveWorkerArgs, a3 HnswAdaptiveWorkerArgs, a4 HnswAdaptiveWorkerArgs) {
	t1 := spawn hnsw_adaptive_worker(a1)
	t2 := spawn hnsw_adaptive_worker(a2)
	t3 := spawn hnsw_adaptive_worker(a3)
	t4 := spawn hnsw_adaptive_worker(a4)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn test_hnsw_adaptive_filtered_selector_plans_and_tsan() ! {
	ctx := bctx.background()
	dim := 4
	n_vecs := 180
	mut flat := new_flat_index(FlatConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         n_vecs + 16
		max_containers:      16
		memory_budget_bytes: 524288
		checksum:            .crc32c
	})!
	mut hnsw := new_hnsw_index(HnswConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   8
		ef_construction:     32
		max_levels:          8
		max_vectors:         n_vecs + 16
		max_slots:           n_vecs + 32
		max_containers:      16
		memory_budget_bytes: 1048576
		seed:                random.seed_from_u64(42)
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	})!
	mut rng := random.seeded(random.seed_from_u64(43), .pcg32_v1)!
	mut v := []f64{len: dim, cap: dim}
	defer {
		unsafe { v.free() }
	}
	for id := 1; id <= n_vecs; id++ {
		for j in 0 .. dim {
			v[j] = rng.uniform_f64(-1.0, 1.0)!
		}
		flat.add(VectorId(id), v)!
		hnsw.add(VectorId(id), v)!
	}
	for id := 1; id <= 10; id++ {
		_ = flat.remove(VectorId(id))!
		_ = hnsw.remove(VectorId(id))!
	}

	mut sparse_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	for id := 1; id <= 20; id++ {
		vec_test_bm_add(mut sparse_bm, u32(id))
	}
	q := [0.25, -0.25, 0.5, -0.5]
	defer {
		unsafe { q.free() }
	}
	mut ex_sp := flat.nearest_filtered(&ctx, q, 5, &sparse_bm)!
	mut ad_sp := hnsw.nearest_filtered(&ctx, q, 5, &sparse_bm, HnswSearchOptions{
		ef_search:              16
		filter_plan:            .adaptive
		exact_filter_threshold: 30
	})!
	assert ad_sp.plan_used() == .exact_flat
	assert ad_sp.len() == ex_sp.len() && ad_sp.len() == 5
	for i in 0 .. 5 {
		assert ad_sp.at(i)!.id == ex_sp.at(i)!.id
		assert math.f64_bits(ad_sp.at(i)!.distance) == math.f64_bits(ex_sp.at(i)!.distance)
	}
	ex_sp.destroy()
	ad_sp.destroy()

	mut dense_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	for id := 11; id <= n_vecs; id++ {
		vec_test_bm_add(mut dense_bm, u32(id))
	}
	mut ad_dn := hnsw.nearest_filtered(&ctx, q, 5, &dense_bm, HnswSearchOptions{
		ef_search:              32
		filter_plan:            .adaptive
		exact_filter_threshold: 30
	})!
	assert ad_dn.plan_used() == .hnsw_graph
	assert ad_dn.len() == 5
	ad_dn.destroy()
	dense_bm.destroy()

	// Exercise exact_filtered_scan_locked branch where allow_card > live_n under .force_exact!
	mut huge_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	for id := 1; id <= 300; id++ {
		vec_test_bm_add(mut huge_bm, u32(id))
	}
	mut ex_hg := flat.nearest_filtered(&ctx, q, 5, &huge_bm)!
	mut fe_hg := hnsw.nearest_filtered(&ctx, q, 5, &huge_bm, HnswSearchOptions{
		ef_search:   16
		filter_plan: .force_exact
	})!
	assert fe_hg.plan_used() == .exact_flat && fe_hg.len() == ex_hg.len() && fe_hg.len() == 5
	for i in 0 .. 5 {
		assert fe_hg.at(i)!.id == ex_hg.at(i)!.id
		assert math.f64_bits(fe_hg.at(i)!.distance) == math.f64_bits(ex_hg.at(i)!.distance)
	}
	fe_hg.destroy()
	ex_hg.destroy()
	huge_bm.destroy()

	if mut bad := hnsw.nearest_filtered(&ctx, q, 5, &sparse_bm, HnswSearchOptions{
		ef_search:              16
		filter_plan:            .adaptive
		exact_filter_threshold: -1
	})
	{
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_options
		errors.destroy_error(err)
	}
	sparse_bm.destroy()
	flat.destroy()

	mut box := &HnswAdaptiveTsanBox{}
	a1 := HnswAdaptiveWorkerArgs{ hnsw: hnsw.clone_handle()!, dim: dim, errors: &box.errors }
	a2 := HnswAdaptiveWorkerArgs{ hnsw: hnsw.clone_handle()!, dim: dim, errors: &box.errors }
	a3 := HnswAdaptiveWorkerArgs{ hnsw: hnsw.clone_handle()!, dim: dim, errors: &box.errors }
	a4 := HnswAdaptiveWorkerArgs{ hnsw: hnsw.clone_handle()!, dim: dim, errors: &box.errors }
	run_hnsw_adaptive_workers(a1, a2, a3, a4)
	errs := stdatomic.load_i64(&box.errors)
	unsafe { free(box) }
	hnsw.destroy()
	assert errs == 0
}

fn test_hardening_hnsw_tombstone_shns_roundtrip_and_compact() ! {
	ctx := bctx.background()
	// 1. All-tombstoned re-add where tombstoned slot level > new entry_slot level
	//    must round-trip cleanly through SHNS encode_bytes/decode_hnsw_bytes.
	mut found_higher_tomb := false
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	for s in u64(1) .. u64(64) {
		cfg_t := HnswConfig{
			...make_hnsw_cfg(2, .l2, 262144)
			m:          2
			max_levels: 8
			seed:       random.seed_from_u64(s)
		}
		mut h := new_hnsw_index(cfg_t)!
		h.add(1, v1)!
		lvl0 := h.stats().max_level
		if lvl0 >= 1 {
			_ = h.remove(1)!
			h.add(2, v2)!
			if h.stats().max_level < lvl0 {
				found_higher_tomb = true
				raw := h.encode_bytes()!
				if mut h2 := decode_hnsw_bytes(raw, cfg_t) {
					unsafe { raw.free() }
					assert h2.len() == 1 && h2.contains(2) && !h2.contains(1)
					assert h2.tombstone_count() == 1
					mut res := h2.nearest(&ctx, v2, 1, HnswSearchOptions{ ef_search: 4 })!
					assert res.len() == 1 && res.at(0)!.id == 2
					res.destroy()
					h2.destroy()
					h.destroy()
					break
				} else {
					errors.destroy_error(err)
					unsafe { raw.free() }
					h.destroy()
					assert false
				}
			}
		}
		h.destroy()
	}
	assert found_higher_tomb

	// 2. Heavy 80% tombstoning across all 3 filter plans + dense allow_ids fallback +
	//    all-tombstoned compact reset.
	mut h_tomb := new_hnsw_index(make_hnsw_cfg(2, .l2, 262144))!
	mut flat_ref := new_flat_index(make_flat_cfg(2, .l2, .id_asc, 65536))!
	mut pt := [0.0, 0.0]
	defer {
		unsafe { pt.free() }
	}
	for i in 1 .. 41 {
		pt[0] = f64(i) * 0.25
		pt[1] = f64((i * 7) % 13) * 0.5
		h_tomb.add(VectorId(i), pt)!
		flat_ref.add(VectorId(i), pt)!
	}
	for i in 1 .. 33 {
		_ = h_tomb.remove(VectorId(i))!
		_ = flat_ref.remove(VectorId(i))!
	}
	assert h_tomb.len() == 8 && h_tomb.tombstone_count() == 32
	mut dense_allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	for id in 33 .. 600 {
		vec_test_bm_add(mut dense_allow, u32(id))
	}
	mut ex_f := flat_ref.nearest_filtered(&ctx, v1, 5, &dense_allow)!
	mut h_ex := h_tomb.nearest_filtered(&ctx, v1, 5, &dense_allow, HnswSearchOptions{
		ef_search:   8
		filter_plan: .force_exact
	})!
	mut h_ad := h_tomb.nearest_filtered(&ctx, v1, 5, &dense_allow, HnswSearchOptions{
		ef_search:   8
		filter_plan: .adaptive
	})!
	// Force dense-filter fallback (allow_card=564 > total_slots=40, only 4 live IDs allowed < k=8).
	mut dense_fb_allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	for id in 37 .. 600 {
		vec_test_bm_add(mut dense_fb_allow, u32(id))
	}
	mut ex_fb := flat_ref.nearest_filtered(&ctx, v1, 8, &dense_fb_allow)!
	mut h_fh := h_tomb.nearest_filtered(&ctx, v1, 8, &dense_fb_allow, HnswSearchOptions{
		ef_search:   8
		filter_plan: .force_hnsw
	})!
	assert h_ex.plan_used() == .exact_flat && h_ex.len() == ex_f.len()
	assert h_ad.len() == ex_f.len()
	assert h_fh.plan_used() == .hnsw_with_fallback && h_fh.len() == ex_fb.len() && h_fh.len() == 4
	for i in 0 .. ex_f.len() {
		assert h_ex.at(i)!.id == ex_f.at(i)!.id
		assert math.f64_bits(h_ex.at(i)!.distance) == math.f64_bits(ex_f.at(i)!.distance)
	}
	for i in 0 .. ex_fb.len() {
		assert h_fh.at(i)!.id == ex_fb.at(i)!.id
		assert math.f64_bits(h_fh.at(i)!.distance) == math.f64_bits(ex_fb.at(i)!.distance)
	}
	ex_f.destroy()
	ex_fb.destroy()
	h_ex.destroy()
	h_ad.destroy()
	h_fh.destroy()
	dense_fb_allow.destroy()
	dense_allow.destroy()
	flat_ref.destroy()

	for i in 33 .. 41 {
		_ = h_tomb.remove(VectorId(i))!
	}
	assert h_tomb.len() == 0 && h_tomb.tombstone_count() == 40
	mut r_empty := h_tomb.nearest(&ctx, v1, 3, HnswSearchOptions{ ef_search: 4 })!
	assert r_empty.len() == 0 && r_empty.plan_used() == .exact_flat
	r_empty.destroy()
	reclaimed := h_tomb.compact(&ctx)!
	assert reclaimed == 40
	st_after := h_tomb.stats()
	assert st_after.live_count == 0 && st_after.tombstone_count == 0
	assert st_after.total_slots == 0 && st_after.max_level == -1
	assert st_after.memory_used_bytes == 0
	h_tomb.destroy()
}

fn test_hardening_hnsw_zero_norm_huge_k_and_truncated_shns() ! {
	ctx := bctx.background()
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	z2 := [0.0, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
			z2.free()
		}
	}

	// 1. Cosine + raw + zero_norm=.reject must reject zero-norm on add(), empty index, empty filter, and disjoint filter.
	cos_cfg := HnswConfig{
		...make_hnsw_cfg(2, .cosine, 262144)
		normalize: .raw
		zero_norm: .reject
	}
	mut h_cos := new_hnsw_index(cos_cfg)!
	if _ := h_cos.add(1, z2) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	assert h_cos.len() == 0
	if mut bad := h_cos.nearest(&ctx, z2, 1, HnswSearchOptions{ ef_search: 4 }) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	mut empty_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	if mut bad := h_cos.nearest_filtered(&ctx, z2, 1, &empty_bm, HnswSearchOptions{
		ef_search:   4
		filter_plan: .adaptive
	}) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	empty_bm.destroy()
	h_cos.add(1, v1)!
	mut disjoint_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	vec_test_bm_add(mut disjoint_bm, 999)
	if mut bad := h_cos.nearest_filtered(&ctx, z2, 1, &disjoint_bm, HnswSearchOptions{
		ef_search:   4
		filter_plan: .force_exact
	}) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	disjoint_bm.destroy()
	h_cos.destroy()

	// FlatIndex raw cosine + .reject must also reject zero-norm add() and SVFL decode.
	flat_cos_cfg := FlatConfig{
		...make_flat_cfg(2, .cosine, .id_asc, 65536)
		normalize: .raw
		zero_norm: .reject
	}
	mut f_cos := new_flat_index(flat_cos_cfg)!
	if _ := f_cos.add(1, z2) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	assert f_cos.len() == 0
	f_cos.destroy()

	// 2. Huge k / ef_search on a tiny HnswIndex must cap internal allocations by live/total slots.
	mut h_bigk := new_hnsw_index(make_hnsw_cfg(2, .l2, 262144))!
	h_bigk.add(1, v1)!
	h_bigk.add(2, v2)!
	mut r_bk := h_bigk.nearest(&ctx, v1, max_int, HnswSearchOptions{ ef_search: max_int })!
	assert r_bk.len() == 2 && r_bk.at(0)!.id == 1
	r_bk.destroy()
	mut allow1 := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	vec_test_bm_add(mut allow1, 1)
	mut r_bk_ex := h_bigk.nearest_filtered(&ctx, v1, max_int, &allow1, HnswSearchOptions{
		ef_search:   max_int
		filter_plan: .force_exact
	})!
	assert r_bk_ex.len() == 1 && r_bk_ex.at(0)!.id == 1
	r_bk_ex.destroy()
	mut r_bk_fb := h_bigk.nearest_filtered(&ctx, v1, max_int, &allow1, HnswSearchOptions{
		ef_search:   max_int
		filter_plan: .force_hnsw
	})!
	assert r_bk_fb.len() == 1 && r_bk_fb.at(0)!.id == 1
	r_bk_fb.destroy()
	allow1.destroy()
	h_bigk.destroy()

	// 3. Truncated SHNS declaring huge total_slots must fail closed with err_corrupt without OOM.
	cfg_huge_slots := HnswConfig{
		...make_hnsw_cfg(2, .l2, u64(1) << 40)
		max_vectors: 1000000
		max_slots:   1000000
	}
	mut bad_hdr := []u8{len: 36, cap: 36}
	defer {
		unsafe { bad_hdr.free() }
	}
	bad_hdr[0] = hnsw_magic[0]
	bad_hdr[1] = hnsw_magic[1]
	bad_hdr[2] = hnsw_magic[2]
	bad_hdr[3] = hnsw_magic[3]
	put_u16_le(mut bad_hdr, 4, vector_format_version)
	put_u32_le(mut bad_hdr, 6, u32(cfg_huge_slots.dim))
	bad_hdr[10] = u8(cfg_huge_slots.metric)
	bad_hdr[11] = u8(cfg_huge_slots.fp_mode)
	bad_hdr[12] = u8(cfg_huge_slots.normalize)
	bad_hdr[13] = u8(cfg_huge_slots.zero_norm)
	bad_hdr[14] = u8(cfg_huge_slots.tie_break)
	bad_hdr[15] = u8(cfg_huge_slots.neighbor_select)
	put_u32_le(mut bad_hdr, 16, u32(cfg_huge_slots.m))
	put_u32_le(mut bad_hdr, 20, u32(cfg_huge_slots.max_levels))
	put_u32_le(mut bad_hdr, 24, u32(1000000))
	put_i32_le(mut bad_hdr, 28, 0)
	put_i32_le(mut bad_hdr, 32, 0)
	bad_frame := rewrap_corrupt_payload(bad_hdr)!
	defer {
		unsafe { bad_frame.free() }
	}
	if mut dec_bad := decode_hnsw_bytes(bad_frame, cfg_huge_slots) {
		dec_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	// 4. Valid SHNS exceeding decoder's memory_budget_bytes fails closed with err_limit_exceeded.
	mut h_b := new_hnsw_index(make_hnsw_cfg(2, .l2, 262144))!
	h_b.add(1, v1)!
	h_b.add(2, v2)!
	raw_b := h_b.encode_bytes()!
	h_b.destroy()
	defer {
		unsafe { raw_b.free() }
	}
	tight_b_cfg := make_hnsw_cfg(2, .l2, 64)
	if mut dec_tight := decode_hnsw_bytes(raw_b, tight_b_cfg) {
		dec_tight.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_hardening_hnsw_small_m_churn_shns_and_subnormal_l2_normalize() ! {
	// 1. M1 regression: aggressive upsert/remove churn with small m=2, max_levels=8 must preserve
	//    SHNS entry_slot/max_level invariants across every single step (including seed 24).
	mut rng := random.seeded(random.seed_from_u64(24), .pcg32_v1)!
	mut pt := [0.0, 0.0]
	defer {
		unsafe { pt.free() }
	}
	for seed_i in u64(22) .. u64(27) {
		cfg_c := HnswConfig{
			...make_hnsw_cfg(2, .l2, 262144)
			m:               2
			ef_construction: 4
			max_levels:      8
			max_vectors:     16
			max_slots:       256
			seed:            random.seed_from_u64(seed_i)
		}
		mut hc := new_hnsw_index(cfg_c)!
		for _ in 0 .. 120 {
			id := VectorId(1 + int(rng.next_u64_bounded(12)!))
			op := int(rng.next_u64_bounded(3)!)
			if op == 0 {
				_ = hc.remove(id)!
			} else {
				pt[0] = rng.uniform_f64(-10.0, 10.0)!
				pt[1] = rng.uniform_f64(-10.0, 10.0)!
				hc.upsert(id, pt)!
			}
			raw := hc.encode_bytes()!
			if mut dec := decode_hnsw_bytes(raw, cfg_c) {
				assert dec.len() == hc.len()
				dec.destroy()
				unsafe { raw.free() }
			} else {
				errors.destroy_error(err)
				unsafe { raw.free() }
				hc.destroy()
				assert false
			}
		}
		hc.destroy()
	}

	// 2. M2 regression: smallest subnormal [5e-324, 5e-324, 0, 0] must normalize to exact unit
	//    norm (1.0) and round-trip cleanly through both FlatIndex (SVFL) and HnswIndex (SHNS).
	sub4 := [math.f64_from_bits(1), math.f64_from_bits(1), 0.0, 0.0]
	mut out4 := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			sub4.free()
			out4.free()
		}
	}
	_ = normalize_into(sub4, mut out4, .reject)!
	out_norm := math.sqrt(out4[0] * out4[0] + out4[1] * out4[1] + out4[2] * out4[2] +
		out4[3] * out4[3])
	assert math.abs(out_norm - 1.0) < 1e-12

	f_cfg := FlatConfig{
		...make_flat_cfg(4, .cosine, .id_asc, 65536)
		normalize: .l2_normalize
	}
	mut fl := new_flat_index(f_cfg)!
	fl.add(1, sub4)!
	raw_fl := fl.encode_bytes()!
	fl.destroy()
	defer {
		unsafe { raw_fl.free() }
	}
	mut fl2 := decode_flat_bytes(raw_fl, f_cfg)!
	assert fl2.len() == 1 && fl2.contains(1)
	fl2.destroy()

	h_cfg := HnswConfig{
		...make_hnsw_cfg(4, .cosine, 262144)
		normalize: .l2_normalize
	}
	mut hn := new_hnsw_index(h_cfg)!
	hn.add(1, sub4)!
	raw_hn := hn.encode_bytes()!
	hn.destroy()
	defer {
		unsafe { raw_hn.free() }
	}
	mut hn2 := decode_hnsw_bytes(raw_hn, h_cfg)!
	assert hn2.len() == 1 && hn2.contains(1)
	hn2.destroy()
}

fn test_hardening_adv_c1_m1_m3_m4_m6_n2_invariants() ! {
	ctx := bctx.background()
	// C1 regression: reciprocal heuristic pruning overflow (+1e154 vs -1e154) must fail
	// atomically with zero partial graph mutation and zero leaks under -gc none.
	c1_cfg := HnswConfig{
		dim:                 1
		metric:              .l2_squared
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   2
		ef_construction:     2
		max_levels:          1
		max_vectors:         16
		max_slots:           16
		max_containers:      4
		memory_budget_bytes: 262144
		seed:                random.seed_from_u64(1)
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
	// Construct valid 5-slot SHNS: slot 0=[0.0] linked to slots 1..4=[+1e154,-1e154,+1e154,-1e154].
	// Payload: 36 + 5*(9+8) + (5 + 4*2)*4 = 36 + 85 + 52 = 173 bytes.
	mut c1_pay := []u8{len: 173, cap: 173}
	defer {
		unsafe { c1_pay.free() }
	}
	c1_pay[0] = hnsw_magic[0]
	c1_pay[1] = hnsw_magic[1]
	c1_pay[2] = hnsw_magic[2]
	c1_pay[3] = hnsw_magic[3]
	put_u16_le(mut c1_pay, 4, vector_format_version)
	put_u32_le(mut c1_pay, 6, 1)
	c1_pay[10] = u8(c1_cfg.metric)
	c1_pay[11] = u8(c1_cfg.fp_mode)
	c1_pay[12] = u8(c1_cfg.normalize)
	c1_pay[13] = u8(c1_cfg.zero_norm)
	c1_pay[14] = u8(c1_cfg.tie_break)
	c1_pay[15] = u8(c1_cfg.neighbor_select)
	put_u32_le(mut c1_pay, 16, 2)
	put_u32_le(mut c1_pay, 20, 1)
	put_u32_le(mut c1_pay, 24, 5)
	put_i32_le(mut c1_pay, 28, 0)
	put_i32_le(mut c1_pay, 32, 0)
	mut pos := 36
	// Slot 0: id=1, [0.0], links=[1,2,3,4]
	put_u32_le(mut c1_pay, pos, 1)
	pos += 4
	c1_pay[pos] = 0
	pos++
	put_i32_le(mut c1_pay, pos, 0)
	pos += 4
	put_u64_le(mut c1_pay, pos, math.f64_bits(0.0))
	pos += 8
	put_u32_le(mut c1_pay, pos, 4)
	pos += 4
	for nb in u32(1) .. u32(5) {
		put_u32_le(mut c1_pay, pos, nb)
		pos += 4
	}
	// Slots 1..4: id=2..5, [+1e154,-1e154,+1e154,-1e154], links=[0]
	c1_vals := [1e154, -1e154, 1e154, -1e154]
	defer {
		unsafe { c1_vals.free() }
	}
	for si in 0 .. 4 {
		put_u32_le(mut c1_pay, pos, u32(si + 2))
		pos += 4
		c1_pay[pos] = 0
		pos++
		put_i32_le(mut c1_pay, pos, 0)
		pos += 4
		put_u64_le(mut c1_pay, pos, math.f64_bits(c1_vals[si]))
		pos += 8
		put_u32_le(mut c1_pay, pos, 1)
		pos += 4
		put_u32_le(mut c1_pay, pos, 0)
		pos += 4
	}
	assert pos == c1_pay.len
	c1_frame := rewrap_corrupt_payload(c1_pay)!
	defer {
		unsafe { c1_frame.free() }
	}
	mut hc1 := decode_hnsw_bytes(c1_frame, c1_cfg)!
	before_c1 := hc1.encode_bytes()!
	used_c1 := hc1.stats().memory_used_bytes
	z1 := [0.0]
	defer {
		unsafe {
			before_c1.free()
			z1.free()
		}
	}
	if _ := hc1.add(6, z1) {
		hc1.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert hc1.len() == 5 && hc1.stats().total_slots == 5 && !hc1.contains(6)
	assert hc1.stats().memory_used_bytes == used_c1
	after_c1 := hc1.encode_bytes()!
	assert after_c1.len == before_c1.len
	for i in 0 .. before_c1.len {
		assert after_c1[i] == before_c1[i]
	}
	unsafe { after_c1.free() }
	hc1.destroy()

	// M1 regression: deterministic PCG32(2) entry promotion must connect newly inserted ID 7
	// to promoted live entry ID 6 so unfiltered search finds BOTH ID 7 and ID 6 pre- and post-SHNS!
	m1_cfg := HnswConfig{
		...make_hnsw_cfg(2, .l2, 262144)
		neighbor_select: .simple
		tie_break:       .id_asc
		m:               2
		ef_construction: 4
		max_levels:      2
		seed:            random.seed_from_u64(2)
	}
	mut hm1 := new_hnsw_index(m1_cfg)!
	v_zero := [0.0, 0.0]
	v_one := [1.0, 0.0]
	defer {
		unsafe {
			v_zero.free()
			v_one.free()
		}
	}
	for id in u32(1) .. u32(7) {
		hm1.add(VectorId(id), v_zero)!
	}
	for id in u32(1) .. u32(6) {
		_ = hm1.remove(VectorId(id))!
	}
	hm1.add(7, v_one)!
	mut rm1 := hm1.nearest(&ctx, v_one, 2, HnswSearchOptions{ ef_search: 16 })!
	assert rm1.len() == 2 && rm1.at(0)!.id == 7 && rm1.at(1)!.id == 6
	rm1.destroy()
	raw_m1 := hm1.encode_bytes()!
	hm1.destroy()
	mut hm1_dec := decode_hnsw_bytes(raw_m1, m1_cfg)!
	unsafe { raw_m1.free() }
	mut rm1_d := hm1_dec.nearest(&ctx, v_one, 2, HnswSearchOptions{ ef_search: 16 })!
	assert rm1_d.len() == 2 && rm1_d.at(0)!.id == 7 && rm1_d.at(1)!.id == 6
	rm1_d.destroy()
	hm1_dec.destroy()

	// M3 regression: normalize_into overlap safety (forward overlap, backward overlap, identical).
	mut fwd := [1e-300, 1e-300, 99.0]
	mut bwd := [99.0, 1e-300, 1e-300]
	mut same := [math.f64_from_bits(1), math.f64_from_bits(1)]
	defer {
		unsafe {
			fwd.free()
			bwd.free()
			same.free()
		}
	}
	_ = normalize_into(unsafe { fwd[0..2] }, mut unsafe { fwd[1..3] }, .reject)!
	assert math.abs(math.sqrt(fwd[1] * fwd[1] + fwd[2] * fwd[2]) - 1.0) < 1e-12
	_ = normalize_into(unsafe { bwd[1..3] }, mut unsafe { bwd[0..2] }, .reject)!
	assert math.abs(math.sqrt(bwd[0] * bwd[0] + bwd[1] * bwd[1]) - 1.0) < 1e-12
	_ = normalize_into(same, mut same, .reject)!
	assert math.abs(math.sqrt(same[0] * same[0] + same[1] * same[1]) - 1.0) < 1e-12

	// M4 regression: failed HNSW add() must NOT advance st.rng!
	m4_cfg := HnswConfig{
		...make_hnsw_cfg(1, .l2_squared, 262144)
		m:          2
		max_levels: 4
		seed:       random.seed_from_u64(1)
	}
	mut h4_a := new_hnsw_index(m4_cfg)!
	mut h4_b := new_hnsw_index(m4_cfg)!
	v_huge1 := [1e200]
	defer {
		unsafe { v_huge1.free() }
	}
	for id in u32(1) .. u32(5) {
		h4_a.add(VectorId(id), z1)!
		h4_b.add(VectorId(id), z1)!
	}
	if _ := h4_a.add(99, v_huge1) {
		h4_a.destroy()
		h4_b.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for id in u32(5) .. u32(13) {
		h4_a.add(VectorId(id), z1)!
		h4_b.add(VectorId(id), z1)!
	}
	raw_4a := h4_a.encode_bytes()!
	raw_4b := h4_b.encode_bytes()!
	h4_a.destroy()
	h4_b.destroy()
	assert raw_4a.len == raw_4b.len
	for i in 0 .. raw_4a.len {
		assert raw_4a[i] == raw_4b[i]
	}
	unsafe {
		raw_4a.free()
		raw_4b.free()
	}

	// M6 regression: ef_construction = max_int and adaptive_exact_cutoff overflow saturation.
	m6_cfg := HnswConfig{
		...make_hnsw_cfg(2, .l2, 262144)
		ef_construction: max_int
	}
	mut hm6 := new_hnsw_index(m6_cfg)!
	hm6.add(1, v_zero)!
	hm6.add(2, v_one)!
	assert hm6.len() == 2
	hm6.destroy()
	assert adaptive_exact_cutoff(200, int(u64(1) << 62), 4) == 200

	// N2 regression: SVFL decode max_containers breach must return vector.err_limit_exceeded (110310).
	n2_cfg_wide := make_flat_cfg(2, .l2, .id_asc, 65536)
	mut fn2 := new_flat_index(n2_cfg_wide)!
	fn2.add(1, v_zero)!
	fn2.add(65537, v_one)!
	raw_n2 := fn2.encode_bytes()!
	fn2.destroy()
	defer {
		unsafe { raw_n2.free() }
	}
	n2_cfg_tight := FlatConfig{
		...n2_cfg_wide
		max_containers: 1
	}
	if mut dec_n2 := decode_flat_bytes(raw_n2, n2_cfg_tight) {
		dec_n2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// M1-upsert regression: outgoing old_slot during upsert must be classified alongside
	// tombstones in stage_reciprocal_prunes so it cannot evict its own replacement new_slot!
	m1u_cfg := HnswConfig{
		...make_hnsw_cfg(1, .l2, 262144)
		neighbor_select: .simple
		tie_break:       .id_asc
		m:               2
		ef_construction: 4
		max_levels:      1
		seed:            random.seed_from_u64(1)
	}
	mut hm1u := new_hnsw_index(m1u_cfg)!
	v_one1 := [1.0]
	defer {
		unsafe { v_one1.free() }
	}
	for id in u32(1) .. u32(6) {
		hm1u.add(VectorId(id), z1)!
	}
	hm1u.upsert(5, v_one1)!
	mut rm1u := hm1u.nearest(&ctx, v_one1, 5, HnswSearchOptions{ ef_search: 16 })!
	assert rm1u.len() == 5 && rm1u.at(0)!.id == 5 && math.abs(rm1u.at(0)!.distance) < 1e-12
	rm1u.destroy()
	raw_m1u := hm1u.encode_bytes()!
	hm1u.destroy()
	mut hm1u_d := decode_hnsw_bytes(raw_m1u, m1u_cfg)!
	unsafe { raw_m1u.free() }
	mut rm1u_d := hm1u_d.nearest(&ctx, v_one1, 5, HnswSearchOptions{ ef_search: 16 })!
	assert rm1u_d.len() == 5 && rm1u_d.at(0)!.id == 5 && math.abs(rm1u_d.at(0)!.distance) < 1e-12
	rm1u_d.destroy()
	hm1u_d.destroy()
}
