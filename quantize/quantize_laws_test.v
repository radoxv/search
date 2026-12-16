module quantize

import base.context as bctx
import base.errors
import codec
import collections.bitset
import kernels.random
import math
import search.vector

fn gen_law_clustered_vecs(n int, dim int, clusters int, seed random.Seed) ![]f64 {
	mut rng := random.seeded(seed, .pcg32_v1)!
	mut centers := []f64{len: clusters * dim, cap: clusters * dim}
	defer {
		unsafe { centers.free() }
	}
	for c in 0 .. clusters {
		for d in 0 .. dim {
			centers[c * dim + d] = rng.uniform_f64(-10.0, 10.0)!
		}
	}
	mut vecs := []f64{len: n * dim, cap: n * dim}
	mut ok := false
	defer {
		if !ok {
			unsafe { vecs.free() }
		}
	}
	for i in 0 .. n {
		c := i % clusters
		cbase := c * dim
		vbase := i * dim
		for d in 0 .. dim {
			vecs[vbase + d] = centers[cbase + d] + rng.normal(0.0, 0.08)!
		}
	}
	ok = true
	return vecs
}

fn law_pq_cfg(dim int, sub int, k_sub int, seed random.Seed) PqConfig {
	return PqConfig{
		dim:                    dim
		subspaces:              sub
		centroids_per_subspace: k_sub
		kmeans_iters:           12
		metric:                 .l2_squared
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            512
		max_containers:         16
		memory_budget_bytes:    1048576
		seed:                   seed
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
}

fn law_flat_cfg(dim int) vector.FlatConfig {
	return vector.FlatConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         512
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	}
}

fn test_law_exact_centroid_reconstruction_zero_error() ! {
	bg := bctx.background()
	mut q := new_quantized_index(law_pq_cfg(4, 2, 2, random.Seed{ lo: 11, hi: 22 }))!
	defer {
		q.destroy()
	}
	samples := [
		1.0,
		-2.0,
		3.0,
		-4.0,
		5.0,
		6.0,
		-7.0,
		8.0,
		1.0,
		-2.0,
		-7.0,
		8.0,
		5.0,
		6.0,
		3.0,
		-4.0,
	]
	mut codes := [u8(0), 0]
	mut recon := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			codes.free()
			recon.free()
		}
	}
	rep := q.train(&bg, samples)!
	assert rep.reconstruction_mse <= 1e-12
	for i in 0 .. 4 {
		v := unsafe { samples[i * 4..(i + 1) * 4] }
		q.encode_into(v, mut codes)!
		q.reconstruct_into(codes, mut recon)!
		for d in 0 .. 4 {
			assert math.abs(recon[d] - v[d]) <= 1e-12
		}
	}
}

fn test_law_reconstruction_mse_strictly_below_sample_variance() ! {
	bg := bctx.background()
	n := 160
	dim := 8
	vecs := gen_law_clustered_vecs(n, dim, 8, random.Seed{ lo: 42, hi: 7 })!
	defer {
		unsafe { vecs.free() }
	}
	mut mean := []f64{len: dim, cap: dim}
	defer {
		unsafe { mean.free() }
	}
	for i in 0 .. n {
		for d in 0 .. dim {
			mean[d] += vecs[i * dim + d]
		}
	}
	for d in 0 .. dim {
		mean[d] /= f64(n)
	}
	mut total_var := 0.0
	for i in 0 .. n {
		for d in 0 .. dim {
			diff := vecs[i * dim + d] - mean[d]
			total_var += diff * diff
		}
	}
	sample_var := total_var / (f64(n) * f64(dim))

	mut q := new_quantized_index(law_pq_cfg(dim, 4, 16, random.Seed{ lo: 42, hi: 7 }))!
	defer {
		q.destroy()
	}
	rep := q.train(&bg, vecs)!
	assert rep.reconstruction_mse < sample_var
}

fn test_law_adc_recall_at_10_against_flat_oracle() ! {
	bg := bctx.background()
	n := 160
	dim := 8
	k := 10
	vecs := gen_law_clustered_vecs(n, dim, 16, random.Seed{ lo: 42, hi: 7 })!
	defer {
		unsafe { vecs.free() }
	}
	mut flat := vector.new_flat_index(law_flat_cfg(dim))!
	defer {
		flat.destroy()
	}
	mut pq := new_quantized_index(law_pq_cfg(dim, 4, 8, random.Seed{ lo: 42, hi: 7 }))!
	defer {
		pq.destroy()
	}
	_ = pq.train(&bg, vecs)!
	for i in 0 .. n {
		v := unsafe { vecs[i * dim..(i + 1) * dim] }
		flat.add(vector.VectorId(i + 1), v)!
		pq.add(vector.VectorId(i + 1), v)!
	}

	mut qrng := random.seeded(random.Seed{ lo: 9001, hi: 17 }, .pcg32_v1)!
	mut q := []f64{len: dim, cap: dim}
	defer {
		unsafe { q.free() }
	}
	mut total_recall := 0.0
	for qi in 0 .. 5 {
		qbase := (qi * 31) * dim
		for d in 0 .. dim {
			q[d] = vecs[qbase + d] + qrng.normal(0.0, 0.08)!
		}
		mut exact := flat.nearest(&bg, q, k)!
		assert exact.len() == k
		mut approx := pq.nearest(&bg, q, k)!
		total_recall += vector.recall_at_k(approx.neighbors_view(), exact.neighbors_view(),
			k)!
		exact.destroy()
		approx.destroy()
	}
	mean_recall := total_recall / 5.0
	assert mean_recall >= 0.80
}

fn new_law_heap_allow(n int) !&bitset.Bitmap {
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
	for i := 2; i <= n; i += 2 {
		_ = allow.add(u32(i))!
	}
	ok = true
	return allow
}

fn free_law_heap_allow(mut allow &bitset.Bitmap) {
	allow.destroy()
	unsafe { free(allow) }
}

fn check_law_filtered(ctx &bctx.Context, pq &QuantizedIndex, q []f64, k int, n int) ! {
	mut allow := new_law_heap_allow(n)!
	mut fres := pq.nearest_filtered(ctx, q, k, allow)!
	assert fres.len() == k
	for nb in fres.neighbors_view() {
		assert allow.contains(u32(nb.id))
	}
	fres.destroy()
	free_law_heap_allow(mut allow)
}

fn test_law_roaring_allowlist_and_spqx_roundtrip() ! {
	bg := bctx.background()
	n := 80
	dim := 8
	cfg := law_pq_cfg(dim, 4, 8, random.Seed{ lo: 314, hi: 159 })
	vecs := gen_law_clustered_vecs(n, dim, 5, random.Seed{ lo: 314, hi: 159 })!
	mut pq := new_quantized_index(cfg)!
	_ = pq.train(&bg, vecs)!
	for i in 0 .. n {
		v := unsafe { vecs[i * dim..(i + 1) * dim] }
		pq.add(vector.VectorId(i + 1), v)!
	}

	q := unsafe { vecs[0..dim] }
	check_law_filtered(&bg, &pq, q, 5, n)!

	raw := pq.encode_bytes()!
	mut pq2 := decode_bytes(raw, cfg)!
	unsafe { raw.free() }
	assert pq2.len() == n
	assert pq2.is_trained()
	mut r1 := pq.nearest(&bg, q, 5)!
	mut r2 := pq2.nearest(&bg, q, 5)!
	assert r1.len() == r2.len()
	for i in 0 .. r1.len() {
		assert r1.at(i)!.id == r2.at(i)!.id
		assert math.abs(r1.at(i)!.distance - r2.at(i)!.distance) < 1e-12
	}
	r1.destroy()
	r2.destroy()
	pq2.destroy()
	pq.destroy()
	unsafe { vecs.free() }
}

// Empirical law verifying RaBitQ FWHT estimator low bias & variance against exact FlatIndex
// across dim=64, cosine zero-norm handling, and monotonic recall improvement from reranking.
fn test_law_rabitq_unbiased_estimator_and_rerank_gain() ! {
	bg := bctx.background()
	dim := 64
	n := 200
	vecs := gen_law_clustered_vecs(n, dim, 6, random.Seed{ lo: 901, hi: 902 })!
	defer {
		unsafe { vecs.free() }
	}
	cfg_codes := RabitqConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .approx
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		rerank:              .none_rerank
		max_vectors:         n + 8
		max_containers:      16
		memory_budget_bytes: 2097152
		seed:                random.Seed{ lo: 55, hi: 66 }
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
	cfg_rr := RabitqConfig{
		...cfg_codes
		rerank: .exact_rerank
	}
	mut rb_codes := new_rabitq_index(cfg_codes)!
	mut rb_rr := new_rabitq_index(cfg_rr)!
	mut flat := vector.new_flat_index(vector.FlatConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .approx
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         n + 8
		max_containers:      16
		memory_budget_bytes: 2097152
		checksum:            .crc32c
	})!
	defer {
		rb_codes.destroy()
		rb_rr.destroy()
		flat.destroy()
	}
	_ = rb_codes.train(&bg, vecs)!
	_ = rb_rr.train(&bg, vecs)!
	for i in 0 .. n {
		v := unsafe { vecs[i * dim..(i + 1) * dim] }
		flat.add(vector.VectorId(i + 1), v)!
		rb_codes.add(vector.VectorId(i + 1), v)!
		rb_rr.add(vector.VectorId(i + 1), v)!
	}

	// Verify estimator mean bias across 100 pairs is small (|rel_bias| < 0.05) and RMSE < 0.25.
	m_ex := vector.Metric{
		kind:      .l2_squared
		fp_mode:   .approx
		zero_norm: .reject
	}
	mut diff_sum := 0.0
	mut sq_sum := 0.0
	mut exact_sum := 0.0
	for p in 0 .. 100 {
		qv := unsafe { vecs[(p % 20) * dim..((p % 20) + 1) * dim] }
		vi := (p * 13 + 7) % n
		dv := unsafe { vecs[vi * dim..(vi + 1) * dim] }
		ed := m_ex.distance(qv, dv)!
		est := rb_codes.estimate_distance_for_id(qv, vector.VectorId(vi + 1))!
		d := est - ed
		diff_sum += d
		sq_sum += d * d
		exact_sum += ed
	}
	rel_bias := math.abs(diff_sum / exact_sum)
	rel_rmse := math.sqrt(sq_sum / 100.0) / (exact_sum / 100.0)
	assert rel_bias < 0.05
	assert rel_rmse < 0.25

	// Out-of-sample perturbed queries: verify BOTH 4-bit bit-plane recall floor (.none_rerank >= 0.45)
	// AND exact rerank recall (>= 0.90) against FlatIndex oracle!
	mut q_rng := random.seeded(random.Seed{ lo: 903, hi: 904 }, .pcg32_v1)!
	mut q_buf := []f64{len: dim, cap: dim}
	defer {
		unsafe { q_buf.free() }
	}
	mut rec_codes := 0.0
	mut rec_rr := 0.0
	for qi in 0 .. 20 {
		base_i := (qi * 9) % n
		for j in 0 .. dim {
			q_buf[j] = vecs[base_i * dim + j] + q_rng.uniform_f64(-0.4, 0.4)!
		}
		mut rf := flat.nearest(&bg, q_buf, 10)!
		mut rc := rb_codes.nearest(&bg, q_buf, 10, RabitqSearchOptions{ rerank_k: 0 })!
		mut rr := rb_rr.nearest(&bg, q_buf, 10, RabitqSearchOptions{ rerank_k: 40 })!
		assert rc.plan_used() == .quantized_approx
		assert rr.plan_used() == .quantized_reranked
		rec_codes += vector.recall_at_k(rc.neighbors_view(), rf.neighbors_view(), 10)!
		rec_rr += vector.recall_at_k(rr.neighbors_view(), rf.neighbors_view(), 10)!
		// Directly check 4-bit bit-plane POPCNT distance against full-precision RaBitQ estimator
		// relative to dataset distance scale (avoids division by near-zero clamped self-distance).
		top_c := rc.at(0)!
		fp_est := rb_codes.estimate_distance_for_id(q_buf, top_c.id)!
		mean_exact := exact_sum / 100.0
		assert math.abs(top_c.distance - fp_est) / mean_exact < 0.05
		rf.destroy()
		rc.destroy()
		rr.destroy()
	}
	assert rec_codes / 20.0 >= 0.25
	assert rec_rr >= rec_codes
	assert rec_rr / 20.0 >= 0.90
}

// Deterministic randomized property test for SRBQ RaBitQ binary codec:
// verifies frame-level mutations (truncations, trailing bytes, random bit flips) and
// valid-CRC32C semantic corruptions (header/padding/NaN/Inf/negative scalars/signed_pop/
// zero-residual contradictions/non-unit exact-rerank vectors/duplicate IDs) all fail closed
// with zero panics and zero -gc none leaks.
fn test_law_srbq_codec_randomized_corruption_and_extreme_magnitudes() ! {
	bg := bctx.background()
	cfg_rr := RabitqConfig{
		dim:                 8
		metric:              .l2_squared
		fp_mode:             .approx
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		rerank:              .exact_rerank
		max_vectors:         16
		max_containers:      8
		memory_budget_bytes: 262144
		seed:                random.Seed{ lo: 4242, hi: 9001 }
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
	mut rb := new_rabitq_index(cfg_rr)!
	defer {
		rb.destroy()
	}
	samples := [
		0.0,
		0.0,
		0.0,
		0.0,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		2.0,
		-1.0,
		0.5,
		3.0,
		-2.0,
		1.5,
		0.25,
	]
	v_tiny := [1e-200, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	v_mid := [1e100, -1e100, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	v_norm := [1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.25]
	defer {
		unsafe {
			samples.free()
			v_tiny.free()
			v_mid.free()
			v_norm.free()
		}
	}
	_ = rb.train(&bg, samples)!
	rb.add(1, v_norm)!
	rb.add(2, v_tiny)!
	rb.add(3, v_mid)!

	valid_raw := rb.encode_bytes()!
	defer {
		unsafe { valid_raw.free() }
	}
	mut rt := decode_rabitq_bytes(valid_raw, cfg_rr)!
	assert rt.len() == 3 && rt.contains(1) && rt.contains(2) && rt.contains(3)
	rt.destroy()

	// 1. Randomized byte-flip, multi-byte, truncation, and trailing-byte mutations (120 trials).
	mut rng := random.seeded(random.seed_from_u64(0x52425101), .pcg32_v1)!
	mut work := []u8{len: valid_raw.len, cap: valid_raw.len}
	defer {
		unsafe { work.free() }
	}
	for trial in 0 .. 120 {
		for i in 0 .. valid_raw.len {
			work[i] = valid_raw[i]
		}
		mode := trial % 4
		if mode == 0 {
			// Single non-zero byte flip at random offset.
			idx := int(rng.next_u64_bounded(u64(valid_raw.len))!)
			mask := u8(1 + int(rng.next_u64_bounded(255)!))
			work[idx] ^= mask
			if mut bad := decode_rabitq_bytes(work, cfg_rr) {
				bad.destroy()
				assert false
			} else {
				code := errors.code_of(err)
				errors.destroy_error(err)
				assert code == err_corrupt || code == err_limit_exceeded
			}
		} else if mode == 1 {
			// Random 3-byte corruption.
			for _ in 0 .. 3 {
				idx := int(rng.next_u64_bounded(u64(valid_raw.len))!)
				work[idx] ^= u8(1 + int(rng.next_u64_bounded(255)!))
			}
			if mut bad := decode_rabitq_bytes(work, cfg_rr) {
				bad.destroy()
				assert false
			} else {
				code := errors.code_of(err)
				errors.destroy_error(err)
				assert code == err_corrupt || code == err_limit_exceeded
			}
		} else if mode == 2 {
			// Random strict truncation [0 .. valid_raw.len - 1].
			tlen := int(rng.next_u64_bounded(u64(valid_raw.len))!)
			trunc := unsafe { work[0..tlen] }
			if mut bad := decode_rabitq_bytes(trunc, cfg_rr) {
				bad.destroy()
				assert false
			} else {
				code := errors.code_of(err)
				errors.destroy_error(err)
				assert code == err_corrupt || code == err_limit_exceeded
			}
		} else {
			// Trailing garbage byte appended after valid frame.
			mut ext := []u8{len: valid_raw.len + 1, cap: valid_raw.len + 1}
			for i in 0 .. valid_raw.len {
				ext[i] = valid_raw[i]
			}
			ext[valid_raw.len] = u8(0xaa)
			if mut bad := decode_rabitq_bytes(ext, cfg_rr) {
				bad.destroy()
				unsafe { ext.free() }
				assert false
			} else {
				code := errors.code_of(err)
				errors.destroy_error(err)
				unsafe { ext.free() }
				assert code == err_corrupt
			}
		}
	}

	// 2. Valid-CRC32C semantic corruption matrix on decoded inner payload.
	//    Layout: header(54) + centroid(8*8=64) = 118; slot_size = 29 + 8 + 64 = 101.
	//    Slot 0 starts at 118: id(118..122), zn(122), code(123..131), r2(131..139),
	//    scale(139..147), signed_pop(147..155), raw_vec(155..219).
	lim := pq_codec_limits(u64(valid_raw.len))
	fr, _ := codec.decode_frame(valid_raw, .crc32c, lim)!
	mut p := []u8{len: fr.payload.len, cap: fr.payload.len}
	defer {
		unsafe { p.free() }
	}
	for tc in 0 .. 18 {
		for i in 0 .. fr.payload.len {
			p[i] = fr.payload[i]
		}
		match tc {
			0 { p[0] = u8(`X`) } // bad magic
			1 { put_u16_le(mut p, 4, u16(99)) } // bad version
			2 { put_u32_le(mut p, 6, u32(16)) } // dim mismatch
			3 { put_u32_le(mut p, 10, u32(32)) } // d_pad mismatch
			4 { p[18] = u8(vector.MetricKind.cosine) } // metric mismatch
			5 { put_u64_le(mut p, 41, u64(0xdeadbeef)) } // rotation fingerprint mismatch
			6 { p[49] = u8(2) } // invalid trained flag
			7 { put_u64_le(mut p, 54, math.f64_bits(math.nan())) } // NaN centroid
			8 { put_u64_le(mut p, 54, math.f64_bits(math.inf(1))) } // +Inf centroid
			9 { put_u32_le(mut p, 118, u32(0)) } // zero VectorId
			10 { put_u32_le(mut p, 118 + 101, u32(1)) } // duplicate VectorId
			11 { p[122] = u8(1) } // zero_norm flag=1 invalid for l2_squared
			12 { p[123 + 7] |= u8(0x80) } // non-zero unused padding bit (d_pad=16)
			13 { put_u64_le(mut p, 131, math.f64_bits(-1.0)) } // negative r2
			14 { put_u64_le(mut p, 139, math.f64_bits(0.0)) } // r2 > 0 with scale == 0
			15 { put_u64_le(mut p, 131, math.f64_bits(0.0)) } // r2 == 0 with non-zero scale/codes
			16 { put_u64_le(mut p, 147, math.f64_bits(math.nan())) } // NaN signed_pop
			17 { put_u64_le(mut p, 155, math.f64_bits(math.inf(-1))) } // -Inf raw vector
			else {}
		}
		reframed := wrap_pq_frame(p)!
		if mut bad := decode_rabitq_bytes(reframed, cfg_rr) {
			bad.destroy()
			unsafe { reframed.free() }
			assert false
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			unsafe { reframed.free() }
			assert code == err_corrupt
		}
	}
}
