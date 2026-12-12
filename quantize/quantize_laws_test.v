module quantize

import base.context as bctx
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
