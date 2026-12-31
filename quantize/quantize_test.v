module quantize

import base.context as bctx
import base.errors
import codec
import collections.bitset
import kernels.random
import math
import search.vector
import storage

fn make_pq_cfg(dim int, sub int, k_sub int, budget u64) PqConfig {
	return PqConfig{
		dim:                    dim
		subspaces:              sub
		centroids_per_subspace: k_sub
		kmeans_iters:           8
		metric:                 .l2_squared
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            64
		max_containers:         16
		memory_budget_bytes:    budget
		seed:                   random.Seed{
			lo: 42
			hi: 7
		}
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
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

fn expect_err_code(err IError, expected int) {
	code := errors.code_of(err)
	errors.destroy_error(err)
	assert code == expected
}

fn test_pq_config_validation() {
	if mut q := new_quantized_index(PqConfig{}) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	mut bad_div := make_pq_cfg(7, 2, 4, 65536)
	if mut q := new_quantized_index(bad_div) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	mut bad_k := make_pq_cfg(4, 2, 1, 65536)
	if mut q := new_quantized_index(bad_k) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	mut bad_k_hi := make_pq_cfg(4, 2, 257, 65536)
	if mut q := new_quantized_index(bad_k_hi) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	bad_cos := PqConfig{
		dim:                    4
		subspaces:              2
		centroids_per_subspace: 2
		kmeans_iters:           4
		metric:                 .cosine
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            16
		max_containers:         8
		memory_budget_bytes:    65536
		seed:                   random.seed_from_u64(1)
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
	if mut q := new_quantized_index(bad_cos) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	bad_zn := PqConfig{
		dim:                    4
		subspaces:              2
		centroids_per_subspace: 2
		kmeans_iters:           4
		metric:                 .l2
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .max_distance
		tie_break:              .id_asc
		max_vectors:            16
		max_containers:         8
		memory_budget_bytes:    65536
		seed:                   random.seed_from_u64(1)
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
	if mut q := new_quantized_index(bad_zn) {
		q.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}
}

fn test_pq_untrained_and_insufficient_samples() ! {
	bg := bctx.background()
	mut q := new_quantized_index(make_pq_cfg(4, 2, 4, 65536))!
	defer {
		q.destroy()
	}
	assert q.is_valid()
	assert !q.is_trained()
	assert q.dim() == 4
	assert q.subspaces() == 2
	assert q.len() == 0

	v := [1.0, 2.0, 3.0, 4.0]
	mut codes := [u8(0), 0]
	mut recon := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			v.free()
			codes.free()
			recon.free()
		}
	}
	if _ := q.add(1, v) {
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}
	if _ := q.upsert(1, v) {
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}
	if _ := q.encode_into(v, mut codes) {
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}
	if _ := q.reconstruct_into(codes, mut recon) {
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}
	if mut res := q.nearest(&bg, v, 1) {
		res.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}

	// Only 3 samples for centroids_per_subspace == 4.
	few := [
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		1.0,
		1.0,
		1.0,
		2.0,
		2.0,
		2.0,
		2.0,
	]
	defer {
		unsafe { few.free() }
	}
	if _ := q.train(&bg, few) {
		assert false
	} else {
		expect_err_code(err, err_insufficient_samples)
	}
	assert !q.is_trained()
	assert q.stats().memory_used_bytes == 0
}

fn test_pq_exact_centroids_encode_reconstruct_and_retrain_rejected() ! {
	bg := bctx.background()
	mut q := new_quantized_index(make_pq_cfg(4, 2, 2, 65536))!
	defer {
		q.destroy()
	}
	samples := [
		1.0,
		2.0,
		3.0,
		4.0,
		10.0,
		20.0,
		30.0,
		40.0,
		1.0,
		2.0,
		30.0,
		40.0,
		10.0,
		20.0,
		3.0,
		4.0,
	]
	v := [1.0, 2.0, 3.0, 4.0]
	mut codes := [u8(0), 0]
	mut recon := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			v.free()
			codes.free()
			recon.free()
		}
	}
	rep := q.train(&bg, samples)!
	assert q.is_trained()
	assert rep.samples_used == 4
	assert rep.subspaces == 2
	assert rep.centroids_per_subspace == 2
	assert rep.reconstruction_mse < 1e-12

	q.encode_into(v, mut codes)!
	q.reconstruct_into(codes, mut recon)!
	for i in 0 .. 4 {
		assert math.abs(recon[i] - v[i]) < 1e-12
	}

	if _ := q.train(&bg, samples) {
		assert false
	} else {
		expect_err_code(err, err_already_trained)
	}
}

fn test_pq_encode_subnormal_vector_with_aliased_output() ! {
	bg := bctx.background()
	cfg := PqConfig{
		...make_pq_cfg(4, 4, 2, 65536)
		normalize: .l2_normalize
	}
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
	tiny := math.f64_from_bits(1)
	v := [tiny, -tiny, tiny, -tiny]
	mut backing := []f64{len: v.len}
	mut expected := []u8{len: cfg.subspaces}
	defer {
		unsafe {
			samples.free()
			v.free()
			backing.free()
			expected.free()
		}
	}
	_ = q.train(&bg, samples)!
	q.add(1, v)!
	q.get_codes_into(1, mut expected)!
	offsets := [0, 13, 28]!
	for offset in offsets {
		for i, x in v {
			backing[i] = x
		}
		mut dst := unsafe { (&u8(backing.data) + offset).vbytes(cfg.subspaces) }
		q.encode_into(backing, mut dst)!
		assert dst == expected
	}
}

fn test_pq_duplicate_zero_mass_training_samples() ! {
	bg := bctx.background()
	mut q := new_quantized_index(make_pq_cfg(4, 2, 4, 65536))!
	defer {
		q.destroy()
	}
	samples := [
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	v := [5.0, 5.0, 5.0, 5.0]
	mut recon := [0.0, 0.0, 0.0, 0.0]
	mut codes := [u8(0), 0]
	defer {
		unsafe {
			samples.free()
			v.free()
			recon.free()
			codes.free()
		}
	}
	rep := q.train(&bg, samples)!
	assert math.is_finite(rep.reconstruction_mse)
	assert rep.reconstruction_mse < 1e-12
	q.encode_into(v, mut codes)!
	q.reconstruct_into(codes, mut recon)!
	for x in recon {
		assert math.abs(x - 5.0) < 1e-12
	}
}

fn test_pq_cosine_max_distance_zero_norm_both_sides() ! {
	bg := bctx.background()
	cfg := PqConfig{
		dim:                    4
		subspaces:              2
		centroids_per_subspace: 2
		kmeans_iters:           4
		metric:                 .cosine
		fp_mode:                .strict
		normalize:              .l2_normalize
		zero_norm:              .max_distance
		tie_break:              .id_asc
		max_vectors:            16
		max_containers:         8
		memory_budget_bytes:    65536
		seed:                   random.seed_from_u64(9)
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [
		1.0,
		0.0,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		0.0,
	]
	unit := [1.0, 0.0, 0.0, 0.0]
	zero := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			unit.free()
			zero.free()
		}
	}
	_ = q.train(&bg, samples)!
	q.add(1, unit)!
	q.add(2, zero)!

	// Non-zero query vs zero-norm stored vector -> 2.0.
	mut r1 := q.nearest(&bg, unit, 2)!
	defer {
		r1.destroy()
	}
	assert r1.len() == 2
	assert r1.at(0)!.id == 1
	assert r1.at(1)!.id == 2
	assert math.abs(r1.at(1)!.distance - 2.0) < 1e-12

	// Zero-norm query vs stored vectors -> both 2.0, tie-broken by id_asc.
	mut r2 := q.nearest(&bg, zero, 2)!
	defer {
		r2.destroy()
	}
	assert r2.len() == 2
	assert r2.at(0)!.id == 1
	assert r2.at(1)!.id == 2
	assert math.abs(r2.at(0)!.distance - 2.0) < 1e-12
	assert math.abs(r2.at(1)!.distance - 2.0) < 1e-12

	// Also verify .reject policy fails closed with err_zero_norm.
	cfg_rej := PqConfig{
		...cfg
		zero_norm: .reject
	}
	mut q_rej := new_quantized_index(cfg_rej)!
	defer {
		q_rej.destroy()
	}
	_ = q_rej.train(&bg, samples)!
	if _ := q_rej.add(1, zero) {
		assert false
	} else {
		expect_err_code(err, err_zero_norm)
	}
}

fn new_heap_allow(ids []u32) !&bitset.Bitmap {
	mut allow := unsafe { &bitset.Bitmap(malloc(sizeof(bitset.Bitmap))) }
	unsafe {
		*allow = bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 }) or {
			free(allow)
			return err
		}
	}
	mut ok := false
	defer {
		if !ok {
			allow.destroy()
			unsafe { free(allow) }
		}
	}
	for id in ids {
		_ = allow.add(id)!
	}
	ok = true
	return allow
}

fn free_heap_allow(mut allow &bitset.Bitmap) {
	allow.destroy()
	unsafe { free(allow) }
}

fn check_pq_filtered(ctx &bctx.Context, q &QuantizedIndex, query []f64, k int) ! {
	ids := [u32(2), 3]
	defer {
		unsafe { ids.free() }
	}
	mut allow := new_heap_allow(ids)!
	mut fres := q.nearest_filtered(ctx, query, k, allow)!
	assert fres.len() == 2
	assert fres.at(0)!.id == 2
	assert fres.at(1)!.id == 3
	fres.destroy()
	free_heap_allow(mut allow)
}

fn test_pq_filtered_remove_upsert_and_error_atomicity() ! {
	bg := bctx.background()
	mut q := new_quantized_index(make_pq_cfg(4, 2, 2, 65536))!
	defer {
		q.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		10.0,
		10.0,
		10.0,
		10.0,
	]
	v0 := [0.0, 0.0, 0.0, 0.0]
	v1 := [10.0, 10.0, 10.0, 10.0]
	bad_dim := [1.0, 2.0]
	nan_v := [math.nan(), 0.0, 0.0, 0.0]
	mut c_out := [u8(9), 9]
	mut r_out := [7.0, 7.0, 7.0, 7.0]
	bad_codes := [u8(0), 2]
	defer {
		unsafe {
			samples.free()
			v0.free()
			v1.free()
			bad_dim.free()
			nan_v.free()
			c_out.free()
			r_out.free()
			bad_codes.free()
		}
	}
	_ = q.train(&bg, samples)!
	q.add(1, v0)!
	q.add(2, v1)!
	q.add(3, v0)!

	// Error atomicity on encode_into / reconstruct_into.
	if _ := q.encode_into(nan_v, mut c_out) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	assert c_out[0] == 9 && c_out[1] == 9

	if _ := q.reconstruct_into(bad_codes, mut r_out) {
		assert false
	} else {
		expect_err_code(err, err_invalid_options)
	}
	assert r_out[0] == 7.0 && r_out[3] == 7.0

	if _ := q.add(4, bad_dim) {
		assert false
	} else {
		expect_err_code(err, err_dim_mismatch)
	}
	assert q.len() == 3

	// Upsert id 2 to v0 and verify get_codes_into.
	q.upsert(2, v0)!
	mut c1 := [u8(0), 0]
	mut c2 := [u8(0), 0]
	defer {
		unsafe {
			c1.free()
			c2.free()
		}
	}
	q.get_codes_into(1, mut c1)!
	q.get_codes_into(2, mut c2)!
	assert c1[0] == c2[0] && c1[1] == c2[1]

	// Filtered search + remove.
	check_pq_filtered(&bg, &q, v0, 5)!

	rm := q.remove(2)!
	assert rm.removed
	assert !q.contains(2)
	assert q.len() == 2
	rm_miss := q.remove(999)!
	assert !rm_miss.removed
}

fn test_pq_memory_budget_and_canceled_training_atomicity() ! {
	// Codebook for dim=4, k=2 is 2*4*8 = 64 bytes. Entry is 2+16 = 18 bytes.
	// Budget = 90 allows codebook (64) + 1 vector (18) = 82, rejects 2nd vector (100 > 90).
	bg := bctx.background()
	mut q := new_quantized_index(make_pq_cfg(4, 2, 2, 90))!
	defer {
		q.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		1.0,
		1.0,
		1.0,
	]
	v := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			v.free()
		}
	}

	mut bg_mut := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	})!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := q.train(&cctx, samples) {
		assert false
	} else {
		expect_err_code(err, err_canceled)
	}
	assert !q.is_trained()
	assert q.stats().memory_used_bytes == 0

	// Now train cleanly with background context.
	_ = q.train(&bg, samples)!
	assert q.is_trained()
	q.add(1, v)!
	assert q.len() == 1
	if _ := q.add(2, v) {
		assert false
	} else {
		expect_err_code(err, err_limit_exceeded)
	}
	assert q.len() == 1
}

fn test_pq_spqx_codec_corrupt_and_store_roundtrip() ! {
	bg := bctx.background()
	cfg := make_pq_cfg(4, 2, 2, 65536)
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	v0 := [0.0, 0.0, 0.0, 0.0]
	v1 := [5.0, 5.0, 5.0, 5.0]
	defer {
		unsafe {
			samples.free()
			v0.free()
			v1.free()
		}
	}
	_ = q.train(&bg, samples)!
	q.add(10, v0)!
	q.add(20, v1)!

	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`p`), `q`, `1`]
	missing_key := [u8(`m`), `i`, `s`]
	defer {
		unsafe {
			key.free()
			missing_key.free()
		}
	}
	_ = q.save_to_store(&bg, mut st, key, .memory_only)!
	mut q2 := load_from_store(&bg, mut st, key, cfg)!
	defer {
		q2.destroy()
	}
	assert q2.is_trained()
	assert q2.len() == 2
	assert q2.contains(10) && q2.contains(20)

	if mut miss := load_from_store(&bg, mut st, missing_key, cfg) {
		miss.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_found)
	}

	mut raw := q.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	raw[raw.len - 1] ^= u8(0xff)
	if mut bad := decode_bytes(raw, cfg) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}

	// Config mismatch rejected.
	raw[raw.len - 1] ^= u8(0xff)
	cfg_diff := make_pq_cfg(4, 4, 2, 65536)
	if mut bad_cfg := decode_bytes(raw, cfg_diff) {
		bad_cfg.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
}

fn test_pq_zero_value_close_and_destroy_idempotent() ! {
	bg := bctx.background()
	mut zq := QuantizedIndex{}
	assert !zq.is_valid()
	assert !zq.is_trained()
	assert zq.len() == 0
	assert zq.dim() == 0
	assert zq.subspaces() == 0
	zq.destroy()
	zq.destroy()

	qvec := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { qvec.free() }
	}
	if mut r := zq.nearest(&bg, qvec, 1) {
		r.destroy()
		assert false
	} else {
		expect_err_code(err, err_uninitialized)
	}

	mut q := new_quantized_index(make_pq_cfg(4, 2, 2, 65536))!
	q.close()!
	q.close()!
	if _ := q.train(&bg, qvec) {
		assert false
	} else {
		expect_err_code(err, err_closed)
	}
	q.destroy()
	q.destroy()
}

fn test_pq_extreme_finite_samples_atomicity_and_reloadability() ! {
	bg := bctx.background()
	cfg := make_pq_cfg(4, 2, 2, 65536)

	// Identical extreme finite samples (1e307) must not overflow in Welford mean update
	// and must produce a finite, SPQX-reloadable codebook.
	mut q_same := new_quantized_index(cfg)!
	defer {
		q_same.destroy()
	}
	same_samples := [
		1e307,
		1e307,
		1e307,
		1e307,
		1e307,
		1e307,
		1e307,
		1e307,
	]
	defer {
		unsafe { same_samples.free() }
	}
	rep := q_same.train(&bg, same_samples)!
	assert q_same.is_trained()
	assert math.is_finite(rep.reconstruction_mse)
	raw := q_same.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut reloaded := decode_bytes(raw, cfg)!
	defer {
		reloaded.destroy()
	}
	assert reloaded.is_trained()

	// Huge-spread finite samples whose MSE overflows f64 must fail atomically with err_nan_or_inf
	// without publishing an unreloadable index or leaking budget.
	mut q_spread := new_quantized_index(cfg)!
	defer {
		q_spread.destroy()
	}
	spread_samples := [
		1e307,
		1e307,
		1e307,
		1e307,
		-1e307,
		-1e307,
		-1e307,
		-1e307,
		1e307,
		-1e307,
		1e307,
		-1e307,
	]
	defer {
		unsafe { spread_samples.free() }
	}
	if _ := q_spread.train(&bg, spread_samples) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	assert !q_spread.is_trained()
	assert q_spread.stats().memory_used_bytes == 0
}

fn test_pq_spqx_zero_norm_flag_rejected_on_l2_squared() ! {
	bg := bctx.background()
	cfg := make_pq_cfg(4, 2, 2, 65536)
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	v0 := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			v0.free()
		}
	}
	_ = q.train(&bg, samples)!
	q.add(1, v0)!

	raw := q.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	limits := pq_codec_limits(u64(raw.len))
	frame, _ := codec.decode_frame(raw, .crc32c, limits)!
	mut bad_payload := []u8{len: frame.payload.len, cap: frame.payload.len}
	defer {
		unsafe { bad_payload.free() }
	}
	for i in 0 .. frame.payload.len {
		bad_payload[i] = frame.payload[i]
	}
	// Payload layout: 28-byte header + codebook (2*4*8 = 64 bytes) + slot 0 (4-byte id + 1-byte zn_flag + 2-byte codes).
	zn_offset := 28 + 2 * 4 * 8 + 4
	bad_payload[zn_offset] = u8(1)
	bad_raw := wrap_pq_frame(bad_payload)!
	defer {
		unsafe { bad_raw.free() }
	}
	if mut bad := decode_bytes(bad_raw, cfg) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
}

fn test_pq_aggregate_lease_and_container_preflight() ! {
	bg := bctx.background()
	mut cfg := make_pq_cfg(4, 2, 2, 65536)
	cfg = PqConfig{
		...cfg
		max_containers: 1
	}
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	v0 := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			v0.free()
		}
	}
	_ = q.train(&bg, samples)!
	assert q.state.budget.active_leases() == 1
	q.add(1, v0)!
	q.add(2, v0)!
	q.upsert(2, v0)!
	assert q.state.budget.active_leases() == 1
	// Adding id in a second Roaring container (>65535) must fail preflight with err_limit_exceeded.
	if _ := q.add(70000, v0) {
		assert false
	} else {
		expect_err_code(err, err_limit_exceeded)
	}
	assert q.len() == 2
	assert q.state.budget.active_leases() == 1
	_ = q.remove(2)!
	assert q.state.budget.active_leases() == 1
}

fn test_pq_max_u32_id_roundtrip() ! {
	bg := bctx.background()
	cfg := make_pq_cfg(4, 2, 2, 65536)
	mut q := new_quantized_index(cfg)!
	defer {
		q.destroy()
	}
	samples := [0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0]
	v := [4.0, 4.0, 4.0, 4.0]
	defer {
		unsafe {
			samples.free()
			v.free()
		}
	}
	_ = q.train(&bg, samples)!
	max_id := vector.VectorId(max_u32)
	q.add(max_id, v)!
	mut res := q.nearest(&bg, v, 1)!
	assert res.len() == 1 && res.at(0)!.id == max_id
	res.destroy()
	raw := q.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut q2 := decode_bytes(raw, cfg)!
	defer {
		q2.destroy()
	}
	assert q2.contains(max_id)
	rm := q2.remove(max_id)!
	assert rm.removed && !q2.contains(max_id)
}

fn rabitq_test_bm_add(mut bm bitset.Bitmap, id u32) {
	if _ := bm.add(id) {
	} else {
		errors.destroy_error(err)
	}
}

fn make_rabitq_cfg(dim int, rerank RerankPolicy, budget u64) RabitqConfig {
	return RabitqConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .approx
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		rerank:              rerank
		max_vectors:         512
		max_containers:      16
		memory_budget_bytes: budget
		seed:                random.seed_from_u64(42)
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
}

fn test_rabitq_lifecycle_validation_and_exact_rerank() ! {
	bg := bctx.background()
	if mut bad := new_rabitq_index(make_rabitq_cfg(16, .unset, 65536)) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_config)
	}

	cfg_rr := make_rabitq_cfg(64, .exact_rerank, 4194304)
	mut rb := new_rabitq_index(cfg_rr)!
	assert rb.is_valid() && !rb.is_trained() && rb.dim() == 64
	mut one := []f64{len: 64, cap: 64, init: 1.0}
	defer {
		unsafe { one.free() }
	}
	if _ := rb.add(1, one) {
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}
	if mut r := rb.nearest(&bg, one, 5, RabitqSearchOptions{ rerank_k: 10 }) {
		r.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_trained)
	}

	dim := 64
	n_vecs := 240
	mut rng := random.seeded(random.seed_from_u64(777), .pcg32_v1)!
	mut centers := []f64{len: 8 * dim, cap: 8 * dim}
	mut data := []f64{len: n_vecs * dim, cap: n_vecs * dim}
	defer {
		unsafe {
			centers.free()
			data.free()
		}
	}
	for i in 0 .. 8 * dim {
		centers[i] = rng.uniform_f64(-2.0, 2.0)!
	}
	for i in 0 .. n_vecs {
		c := i % 8
		for j in 0 .. dim {
			data[i * dim + j] = centers[c * dim + j] + rng.uniform_f64(-0.3, 0.3)!
		}
	}

	rep := rb.train(&bg, data)!
	assert rb.is_trained() && rep.samples_used == n_vecs && rep.padded_dim == 64
	assert rep.mean_alignment > 0.5 && rep.mean_alignment <= 1.0

	if _ := rb.train(&bg, data) {
		assert false
	} else {
		expect_err_code(err, err_already_trained)
	}

	if mut r := rb.nearest(&bg, one, 5, RabitqSearchOptions{ rerank_k: 4 }) {
		r.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_options)
	}

	mut flat := vector.new_flat_index(vector.FlatConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .approx
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         512
		max_containers:      16
		memory_budget_bytes: 4194304
		checksum:            .crc32c
	})!
	cfg_codes := make_rabitq_cfg(dim, .none_rerank, 4194304)
	mut rb_codes := new_rabitq_index(cfg_codes)!
	_ = rb_codes.train(&bg, data)!

	if mut r := rb_codes.nearest(&bg, one, 5, RabitqSearchOptions{ rerank_k: 10 }) {
		r.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_options)
	}

	for i in 0 .. n_vecs {
		v := unsafe { data[i * dim..(i + 1) * dim] }
		flat.add(vector.VectorId(i + 1), v)!
		rb.add(vector.VectorId(i + 1), v)!
		rb_codes.add(vector.VectorId(i + 1), v)!
	}
	assert rb.len() == n_vecs && rb_codes.len() == n_vecs
	assert rb_codes.stats().memory_used_bytes * u64(8) < rb.stats().memory_used_bytes

	mut rec_rr := 0.0
	for qi in 0 .. 16 {
		qv := unsafe { data[qi * dim..(qi + 1) * dim] }
		mut rf := flat.nearest(&bg, qv, 10)!
		mut rrr := rb.nearest(&bg, qv, 10, RabitqSearchOptions{ rerank_k: 40 })!
		rec_rr += vector.recall_at_k(rrr.neighbors_view(), rf.neighbors_view(), 10)!
		rf.destroy()
		rrr.destroy()
	}
	assert rec_rr / 16.0 >= 0.90

	mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	for id := 2; id <= 60; id += 2 {
		rabitq_test_bm_add(mut allow, u32(id))
	}
	q0 := unsafe { data[0..dim] }
	mut r_filt := rb.nearest_filtered(&bg, q0, 5, &allow, RabitqSearchOptions{ rerank_k: 20 })!
	assert r_filt.len() == 5
	for nb in r_filt.neighbors_view() {
		assert allow.contains(u32(nb.id))
	}
	r_filt.destroy()
	allow.destroy()

	rm := rb.remove(2)!
	assert rm.removed && !rb.contains(2) && rb.len() == n_vecs - 1

	mut st := storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             256
		max_wal_record_bytes:  262144
		max_wal_bytes:         524288
		max_keys:              64
		max_versions_per_key:  16
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       262144
		max_scan_rows:         64
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .truncate_corrupt_tail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})!
	key := [u8(`r`), `b`, `q`]
	defer {
		unsafe { key.free() }
	}
	_ = rb.save_to_store(&bg, mut st, key, .memory_only)!
	mut rb2 := load_rabitq_from_store(&bg, mut st, key, cfg_rr)!
	assert rb2.len() == rb.len() && rb2.is_trained() && !rb2.contains(2)
	mut r1 := rb.nearest(&bg, q0, 5, RabitqSearchOptions{ rerank_k: 20 })!
	mut r2 := rb2.nearest(&bg, q0, 5, RabitqSearchOptions{ rerank_k: 20 })!
	assert r1.plan_used() == .quantized_reranked && r2.plan_used() == .quantized_reranked
	for i in 0 .. 5 {
		assert r1.at(i)!.id == r2.at(i)!.id
		assert math.f64_bits(r1.at(i)!.distance) == math.f64_bits(r2.at(i)!.distance)
	}
	r1.destroy()
	r2.destroy()
	mut r_codes_plan := rb_codes.nearest(&bg, q0, 5, RabitqSearchOptions{ rerank_k: 0 })!
	assert r_codes_plan.plan_used() == .quantized_approx
	r_codes_plan.destroy()
	rb2.destroy()
	st.destroy()

	mut raw := rb.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	// Literal seed.hi high-bit mismatch must fail closed (Adv m2)!
	bad_hi_cfg := RabitqConfig{
		...cfg_rr
		seed: random.Seed{
			lo: cfg_rr.seed.lo
			hi: cfg_rr.seed.hi ^ (u64(1) << 63)
		}
	}
	if mut bad := decode_rabitq_bytes(raw, bad_hi_cfg) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
	bad_seed_cfg := RabitqConfig{
		...cfg_rr
		seed: random.seed_from_u64(9999)
	}
	if mut bad := decode_rabitq_bytes(raw, bad_seed_cfg) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
	raw[raw.len - 1] ^= u8(0x55)
	if mut bad := decode_rabitq_bytes(raw, cfg_rr) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
	rb_codes.destroy()
	flat.destroy()
	rb.destroy()
}

fn test_rabitq_extreme_magnitudes_metrics_upsert_and_semantic_srbq_tamper() ! {
	bg := bctx.background()
	// M3: [1e200] squared-norm overflow rejected fail-closed; [1e-200] handled cleanly!
	cfg1 := make_rabitq_cfg(4, .none_rerank, 65536)
	mut rb1 := new_rabitq_index(cfg1)!
	zero4 := [0.0, 0.0, 0.0, 0.0]
	huge4 := [1e200, 0.0, 0.0, 0.0]
	tiny4 := [1e-200, 0.0, 0.0, 0.0]
	norm4 := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe {
			zero4.free()
			huge4.free()
			tiny4.free()
			norm4.free()
		}
	}
	_ = rb1.train(&bg, zero4)!
	if _ := rb1.add(1, huge4) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	assert rb1.len() == 0
	rb1.add(1, tiny4)!
	rb1.upsert(1, norm4)!
	assert rb1.len() == 1
	// Valid-CRC semantic tamper tests (Adv M6): non-zero unused padding bit (d_pad=16) & bad signed_pop.
	raw_ok := rb1.encode_bytes()!
	defer {
		unsafe { raw_ok.free() }
	}
	lim := pq_codec_limits(u64(raw_ok.len))
	fr, _ := codec.decode_frame(raw_ok, .crc32c, lim)!
	mut bad_pad := []u8{len: fr.payload.len, cap: fr.payload.len}
	mut bad_sp := []u8{len: fr.payload.len, cap: fr.payload.len}
	defer {
		unsafe {
			bad_pad.free()
			bad_sp.free()
		}
	}
	for i in 0 .. fr.payload.len {
		bad_pad[i] = fr.payload[i]
		bad_sp[i] = fr.payload[i]
	}
	// Slot 0 starts at 54 + 4*8 = 86; code word is at 86 + 5 = 91 (upper bits 16..63 must be 0).
	bad_pad[91 + 7] |= u8(0x80)
	reframed_pad := wrap_pq_frame(bad_pad)!
	defer {
		unsafe { reframed_pad.free() }
	}
	if mut b := decode_rabitq_bytes(reframed_pad, cfg1) {
		b.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
	// Forge signed_pop (at 86 + 5 + 8 + 16 = 115) to 999.0 with valid CRC.
	put_u64_le(mut bad_sp, 115, math.f64_bits(999.0))
	reframed_sp := wrap_pq_frame(bad_sp)!
	defer {
		unsafe { reframed_sp.free() }
	}
	if mut b := decode_rabitq_bytes(reframed_sp, cfg1) {
		b.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
	rb1.destroy()

	// Cosine with zero_norm: .max_distance + dot_product + l2 metrics coverage (Rev M7).
	cos_cfg := RabitqConfig{
		...cfg1
		metric:    .cosine
		normalize: .l2_normalize
		zero_norm: .max_distance
		rerank:    .exact_rerank
	}
	mut rb_cos := new_rabitq_index(cos_cfg)!
	cos_samples := [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
	v_x := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			cos_samples.free()
			v_x.free()
		}
	}
	_ = rb_cos.train(&bg, cos_samples)!
	rb_cos.add(1, v_x)!
	rb_cos.add(2, zero4)!
	mut rc := rb_cos.nearest(&bg, v_x, 2, RabitqSearchOptions{ rerank_k: 2 })!
	assert rc.len() == 2 && rc.at(0)!.id == 1 && rc.at(1)!.id == 2 && rc.at(1)!.distance == 2.0
	rc.destroy()
	rb_cos.destroy()

	dot_cfg := RabitqConfig{
		...cfg1
		metric: .dot_product
		rerank: .exact_rerank
	}
	mut rb_dot := new_rabitq_index(dot_cfg)!
	_ = rb_dot.train(&bg, cos_samples)!
	rb_dot.add(1, v_x)!
	rb_dot.add(2, norm4)!
	mut rdot := rb_dot.nearest(&bg, norm4, 2, RabitqSearchOptions{ rerank_k: 2 })!
	assert rdot.len() == 2 && rdot.at(0)!.id == 2
	rdot.destroy()
	rb_dot.destroy()

	l2_cfg := RabitqConfig{
		...cfg1
		metric: .l2
		rerank: .exact_rerank
	}
	mut rb_l2 := new_rabitq_index(l2_cfg)!
	_ = rb_l2.train(&bg, cos_samples)!
	rb_l2.add(1, v_x)!
	rb_l2.add(2, norm4)!
	mut rl2 := rb_l2.nearest(&bg, v_x, 2, RabitqSearchOptions{ rerank_k: 2 })!
	assert rl2.len() == 2 && rl2.at(0)!.id == 1 && rl2.at(0)!.distance == 0.0
	rl2.destroy()
	rb_l2.destroy()
}

fn test_hardening_rabitq_tiny_srbq_roundtrip_estimate_overflow_and_norm_check() ! {
	bg := bctx.background()
	// 1. Subnormal/1e-200 residual whose r2 = r_x*r_x underflows to 0.0 must round-trip through SRBQ!
	cfg_tiny := make_rabitq_cfg(4, .none_rerank, 65536)
	mut rb_tiny := new_rabitq_index(cfg_tiny)!
	zero4 := [0.0, 0.0, 0.0, 0.0]
	tiny4 := [1e-200, 0.0, 0.0, 0.0]
	huge4 := [1e200, 0.0, 0.0, 0.0]
	one4 := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			zero4.free()
			tiny4.free()
			huge4.free()
			one4.free()
		}
	}
	_ = rb_tiny.train(&bg, zero4)!
	rb_tiny.add(1, tiny4)!
	raw_tiny := rb_tiny.encode_bytes()!
	defer {
		unsafe { raw_tiny.free() }
	}
	mut rb_tiny_dec := decode_rabitq_bytes(raw_tiny, cfg_tiny)!
	assert rb_tiny_dec.len() == 1 && rb_tiny_dec.contains(1)
	mut rt_res := rb_tiny_dec.nearest(&bg, tiny4, 1, RabitqSearchOptions{ rerank_k: 0 })!
	assert rt_res.len() == 1 && rt_res.at(0)!.id == 1 && math.is_finite(rt_res.at(0)!.distance)
	rt_res.destroy()
	rb_tiny_dec.destroy()
	rb_tiny.destroy()

	// 2. estimate_distance_for_id must reject 1e200 overflow with err_nan_or_inf (never return +Inf/NaN).
	mut rb_est := new_rabitq_index(cfg_tiny)!
	_ = rb_est.train(&bg, zero4)!
	rb_est.add(1, one4)!
	if _ := rb_est.estimate_distance_for_id(huge4, 1) {
		rb_est.destroy()
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	rb_est.destroy()

	// 3. decode_rabitq_bytes must reject non-unit exact_rerank raw vector under .l2_normalize!
	cos_cfg := RabitqConfig{
		...cfg_tiny
		metric:    .cosine
		normalize: .l2_normalize
		zero_norm: .reject
		rerank:    .exact_rerank
	}
	mut rb_cos := new_rabitq_index(cos_cfg)!
	_ = rb_cos.train(&bg, one4)!
	rb_cos.add(1, one4)!
	raw_cos := rb_cos.encode_bytes()!
	rb_cos.destroy()
	defer {
		unsafe { raw_cos.free() }
	}
	lim := pq_codec_limits(u64(raw_cos.len))
	fr, _ := codec.decode_frame(raw_cos, .crc32c, lim)!
	mut bad_norm := []u8{len: fr.payload.len, cap: fr.payload.len}
	defer {
		unsafe { bad_norm.free() }
	}
	for i in 0 .. fr.payload.len {
		bad_norm[i] = fr.payload[i]
	}
	// Header(54) + centroid(4*8=32) + id(4)+zn(1)+code(8)+r2(8)+scale(8)+sp(8) = 123 -> raw_vectors[0].
	put_u64_le(mut bad_norm, 123, math.f64_bits(5.0))
	reframed_norm := wrap_pq_frame(bad_norm)!
	defer {
		unsafe { reframed_norm.free() }
	}
	if mut dec_bad := decode_rabitq_bytes(reframed_norm, cos_cfg) {
		dec_bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}

	// 4. QuantizedIndex.search_adc must reject extreme finite query causing +Inf/NaN in LUT/ADC.
	pq_cfg := PqConfig{
		dim:                    2
		subspaces:              2
		centroids_per_subspace: 2
		kmeans_iters:           4
		metric:                 .dot_product
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            8
		max_containers:         4
		memory_budget_bytes:    65536
		seed:                   random.seed_from_u64(7)
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
	mut pq := new_quantized_index(pq_cfg)!
	defer {
		pq.destroy()
	}
	pq_s := [1e200, 1e200, 1.0, 1.0]
	pq_v := [1e200, 1e200]
	pq_q := [1e200, -1e200]
	defer {
		unsafe {
			pq_s.free()
			pq_v.free()
			pq_q.free()
		}
	}
	_ = pq.train(&bg, pq_s)!
	pq.add(1, pq_v)!
	if mut r_bad := pq.nearest(&bg, pq_q, 1) {
		r_bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	// 5. Empty filter short-circuit on QuantizedIndex.nearest_filtered.
	mut empty_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	defer {
		empty_bm.destroy()
	}
	mut r_ef := pq.nearest_filtered(&bg, pq_v, 1, &empty_bm)!
	assert r_ef.len() == 0 && r_ef.visited_nodes() == 0 && r_ef.plan_used() == .quantized_approx
	r_ef.destroy()

	// 6. M2 regression: subnormal [5e-324, 5e-324, 0, 0] under .l2_normalize + .exact_rerank
	//    must normalize to exact unit norm and round-trip cleanly through SRBQ!
	sub4 := [math.f64_from_bits(1), math.f64_from_bits(1), 0.0, 0.0]
	defer {
		unsafe { sub4.free() }
	}
	mut rb_sub := new_rabitq_index(cos_cfg)!
	_ = rb_sub.train(&bg, one4)!
	rb_sub.add(1, sub4)!
	raw_sub := rb_sub.encode_bytes()!
	rb_sub.destroy()
	defer {
		unsafe { raw_sub.free() }
	}
	mut rb_sub2 := decode_rabitq_bytes(raw_sub, cos_cfg)!
	assert rb_sub2.len() == 1 && rb_sub2.contains(1)
	rb_sub2.destroy()

	// 7. M2 regression: RaBitQ .dot_product preserves directional sign/magnitude for 1e-200
	//    residuals (whose r2 underflows to 0) both before and after SRBQ round-trip!
	dot_tiny_cfg := RabitqConfig{
		...cfg_tiny
		metric: .dot_product
		rerank: .none_rerank
	}
	mut rb_dt := new_rabitq_index(dot_tiny_cfg)!
	neg_tiny4 := [-1e-200, 0.0, 0.0, 0.0]
	defer {
		unsafe { neg_tiny4.free() }
	}
	_ = rb_dt.train(&bg, zero4)!
	rb_dt.add(1, tiny4)!
	rb_dt.add(2, neg_tiny4)!
	d_pos := rb_dt.estimate_distance_for_id(huge4, 1)!
	d_neg := rb_dt.estimate_distance_for_id(huge4, 2)!
	assert d_pos < -0.5 && d_neg > 0.5
	raw_dt := rb_dt.encode_bytes()!
	rb_dt.destroy()
	defer {
		unsafe { raw_dt.free() }
	}
	mut rb_dt2 := decode_rabitq_bytes(raw_dt, dot_tiny_cfg)!
	d_pos2 := rb_dt2.estimate_distance_for_id(huge4, 1)!
	d_neg2 := rb_dt2.estimate_distance_for_id(huge4, 2)!
	assert math.f64_bits(d_pos2) == math.f64_bits(d_pos)
	assert math.f64_bits(d_neg2) == math.f64_bits(d_neg)
	mut r_dt := rb_dt2.nearest(&bg, huge4, 2, RabitqSearchOptions{ rerank_k: 0 })!
	assert r_dt.len() == 2 && r_dt.at(0)!.id == 1 && r_dt.at(1)!.id == 2
	r_dt.destroy()
	rb_dt2.destroy()

	// 8. M6 regression: PQ dim=1, subspaces=1, max_vectors=max_int must not overflow id_to_slot sizing.
	pq_big_cfg := PqConfig{
		...pq_cfg
		dim:         1
		subspaces:   1
		max_vectors: max_int
	}
	mut pq_big := new_quantized_index(pq_big_cfg)!
	pq_big_s := [0.0, 1.0]
	pq_big_v := [1.0]
	defer {
		unsafe {
			pq_big_s.free()
			pq_big_v.free()
		}
	}
	_ = pq_big.train(&bg, pq_big_s)!
	for id in u32(1) .. u32(11) {
		pq_big.add(vector.VectorId(id), pq_big_v)!
	}
	assert pq_big.len() == 10
	pq_big.destroy()

	// 9. N7 regression: PQ ADC accumulation overflow (finite LUT entries summing to +Inf).
	mut pq_acc := new_quantized_index(pq_cfg)!
	defer {
		pq_acc.destroy()
	}
	pq_acc_s := [1.0, 1.0, 0.0, 0.0]
	pq_acc_v := [1.0, 1.0]
	pq_acc_q := [1e308, 1e308]
	defer {
		unsafe {
			pq_acc_s.free()
			pq_acc_v.free()
			pq_acc_q.free()
		}
	}
	_ = pq_acc.train(&bg, pq_acc_s)!
	pq_acc.add(1, pq_acc_v)!
	if mut r_ov := pq_acc.nearest(&bg, pq_acc_q, 1) {
		r_ov.destroy()
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
}
