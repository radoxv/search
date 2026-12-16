// Versioned CRC32C SRBQ binary persistence and storage.Store round-trip for RabitqIndex.
module quantize

import base.context as bctx
import base.errors
import codec
import kernels.numeric
import math
import storage
import storage.pages

const srbq_header_bytes = u64(54)

fn srbq_checked_slot_bytes(dim int, nw int, rerank RerankPolicy) !u64 {
	nw_b := u64(nw) * u64(8)
	raw_b := if rerank == .exact_rerank { u64(dim) * u64(8) } else { u64(0) }
	base := u64(29) // id(4) + zn(1) + r2(8) + scale(8) + signed_pop(8)
	if base > max_u64 - nw_b || base + nw_b > max_u64 - raw_b {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ per-slot size overflow')
	}
	return base + nw_b + raw_b
}

// encode_bytes serializes a RabitqIndex (centroid, codes, metadata, and optional exact-rerank
// vectors) into a CRC32C-framed SRBQ binary snapshot binding literal seed and rotation fingerprint.
pub fn (r &RabitqIndex) encode_bytes() ![]u8 {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	st := r.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	dim := st.cfg.dim
	nw := st.n_words
	cent_bytes := if st.trained { u64(dim) * u64(8) } else { u64(0) }
	per_slot := srbq_checked_slot_bytes(dim, nw, st.cfg.rerank)!
	count_u64 := u64(st.live_count)
	if count_u64 > 0 && per_slot > max_u64 / count_u64 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ payload size overflow')
	}
	slots_bytes := count_u64 * per_slot
	frame_overhead := u64(codec.frame_header_bytes + codec.frame_checksum_bytes)
	if srbq_header_bytes > max_u64 - cent_bytes
		|| srbq_header_bytes + cent_bytes > max_u64 - slots_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ payload size overflow')
	}
	total_u64 := srbq_header_bytes + cent_bytes + slots_bytes
	if total_u64 > u64(max_int) - frame_overhead {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ frame exceeds int capacity')
	}
	total_len := int(total_u64)
	mut buf := []u8{len: total_len, cap: total_len}
	buf[0] = rabitq_magic[0]
	buf[1] = rabitq_magic[1]
	buf[2] = rabitq_magic[2]
	buf[3] = rabitq_magic[3]
	put_u16_le(mut buf, 4, rabitq_format_version)
	put_u32_le(mut buf, 6, u32(dim))
	put_u32_le(mut buf, 10, u32(st.d_pad))
	put_u32_le(mut buf, 14, u32(nw))
	buf[18] = u8(st.cfg.metric)
	buf[19] = u8(st.cfg.fp_mode)
	buf[20] = u8(st.cfg.normalize)
	buf[21] = u8(st.cfg.zero_norm)
	buf[22] = u8(st.cfg.tie_break)
	buf[23] = u8(st.cfg.rerank)
	buf[24] = u8(st.cfg.rng_algo)
	put_u64_le(mut buf, 25, st.cfg.seed.lo)
	put_u64_le(mut buf, 33, st.cfg.seed.hi)
	put_u64_le(mut buf, 41, rabitq_signs_fingerprint(st.signs))
	buf[49] = if st.trained { u8(1) } else { u8(0) }
	put_u32_le(mut buf, 50, u32(st.live_count))
	mut pos := int(srbq_header_bytes)
	if st.trained {
		for j in 0 .. dim {
			put_u64_le(mut buf, pos, math.f64_bits(st.centroid[j]))
			pos += 8
		}
	}
	for slot in 0 .. st.live_count {
		put_u32_le(mut buf, pos, u32(st.slot_ids[slot]))
		pos += 4
		buf[pos] = st.slot_zero_norm[slot]
		pos++
		w_base := slot * nw
		for w in 0 .. nw {
			put_u64_le(mut buf, pos, st.codes[w_base + w])
			pos += 8
		}
		put_u64_le(mut buf, pos, math.f64_bits(st.slot_r2[slot]))
		pos += 8
		put_u64_le(mut buf, pos, math.f64_bits(st.slot_scale[slot]))
		pos += 8
		put_u64_le(mut buf, pos, math.f64_bits(st.slot_signed_pop[slot]))
		pos += 8
		if st.cfg.rerank == .exact_rerank {
			r_base := slot * dim
			for j in 0 .. dim {
				put_u64_le(mut buf, pos, math.f64_bits(st.raw_vectors[r_base + j]))
				pos += 8
			}
		}
	}
	out := wrap_pq_frame(buf) or {
		unsafe { buf.free() }
		return err
	}
	unsafe { buf.free() }
	return out
}

// decode_rabitq_bytes validates framing, literal seed/config parity, semantic code/scalar
// invariants, and budget limits before restoring an SRBQ snapshot against cfg.
pub fn decode_rabitq_bytes(raw []u8, cfg RabitqConfig) !RabitqIndex {
	cfg.validate()!
	d_pad := rabitq_padded_dim(cfg.dim)!
	nw := (d_pad + 63) / 64
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SRBQ frame')
	}
	limits := pq_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_pq_codec_err(err) }
	if consumed != raw.len || !frame.checksum_verified {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing bytes or unverified CRC32C in SRBQ frame')
	}
	mut rd := codec.new_reader(frame.payload, .little, limits) or { return map_pq_codec_err(err) }
	m0 := rd.read_u8() or { return map_pq_codec_err(err) }
	m1 := rd.read_u8() or { return map_pq_codec_err(err) }
	m2 := rd.read_u8() or { return map_pq_codec_err(err) }
	m3 := rd.read_u8() or { return map_pq_codec_err(err) }
	if m0 != rabitq_magic[0] || m1 != rabitq_magic[1] || m2 != rabitq_magic[2]
		|| m3 != rabitq_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SRBQ magic')
	}
	ver := rd.read_u16() or { return map_pq_codec_err(err) }
	if ver != rabitq_format_version {
		return errors.new_literal(err_corrupt, .corrupt, 'unsupported SRBQ version')
	}
	dim_u32 := rd.read_u32() or { return map_pq_codec_err(err) }
	dpad_u32 := rd.read_u32() or { return map_pq_codec_err(err) }
	nw_u32 := rd.read_u32() or { return map_pq_codec_err(err) }
	metric_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	fp_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	norm_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	zn_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	tb_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	rr_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	rng_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	seed_lo := rd.read_u64() or { return map_pq_codec_err(err) }
	seed_hi := rd.read_u64() or { return map_pq_codec_err(err) }
	signs_fp := rd.read_u64() or { return map_pq_codec_err(err) }
	if u64(dim_u32) != u64(cfg.dim) || u64(dpad_u32) != u64(d_pad) || u64(nw_u32) != u64(nw)
		|| metric_u8 != u8(cfg.metric) || fp_u8 != u8(cfg.fp_mode)
		|| norm_u8 != u8(cfg.normalize) || zn_u8 != u8(cfg.zero_norm)
		|| tb_u8 != u8(cfg.tie_break) || rr_u8 != u8(cfg.rerank)
		|| rng_u8 != u8(cfg.rng_algo) || seed_lo != cfg.seed.lo || seed_hi != cfg.seed.hi {
		return errors.new_literal(err_corrupt, .corrupt, 'SRBQ header does not match RabitqConfig')
	}
	expected_signs := rabitq_generate_signs(cfg.seed, cfg.rng_algo, d_pad)!
	expected_fp := rabitq_signs_fingerprint(expected_signs)
	unsafe { expected_signs.free() }
	if signs_fp != expected_fp {
		return errors.new_literal(err_corrupt, .corrupt, 'SRBQ rotation seed fingerprint mismatch')
	}
	trained_u8 := rd.read_u8() or { return map_pq_codec_err(err) }
	if trained_u8 != 0 && trained_u8 != 1 {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SRBQ trained flag')
	}
	is_trained := trained_u8 == 1
	count_u32 := rd.read_u32() or { return map_pq_codec_err(err) }
	if !is_trained && count_u32 > 0 {
		return errors.new_literal(err_corrupt, .corrupt, 'untrained SRBQ snapshot cannot contain vectors')
	}
	if u64(count_u32) > u64(cfg.max_vectors) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ count exceeds max_vectors')
	}
	count := int(count_u32)
	dim := cfg.dim
	per_slot := srbq_checked_slot_bytes(dim, nw, cfg.rerank)!
	cent_bytes := if is_trained { u64(dim) * u64(8) } else { u64(0) }
	if u64(count) > 0 && per_slot > max_u64 / u64(count) {
		return errors.new_literal(err_corrupt, .corrupt, 'SRBQ payload length overflow')
	}
	slots_bytes := u64(count) * per_slot
	if cent_bytes > max_u64 - slots_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'SRBQ payload length overflow')
	}
	expected_rem_u64 := cent_bytes + slots_bytes
	if u64(rd.remaining()) != expected_rem_u64 {
		return errors.new_literal(err_corrupt, .corrupt, 'SRBQ payload length mismatch')
	}
	signs_bytes := u64(rabitq_fwht_rounds) * u64(d_pad)
	meta_bytes := if is_trained { rabitq_metadata_bytes(dim, d_pad) } else { signs_bytes }
	entry_bytes := rabitq_entry_bytes(cfg, nw)
	if u64(count) > 0 && entry_bytes > (max_u64 - meta_bytes) / u64(count) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ exceeds memory_budget_bytes')
	}
	total_mem := meta_bytes + u64(count) * entry_bytes
	if total_mem > cfg.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ exceeds memory_budget_bytes')
	}

	// Pre-validate centroid and every slot's semantic invariants before constructing RabitqState.
	saved_pos := rd.position()
	if is_trained {
		for _ in 0 .. dim {
			v := rd.read_f64() or { return map_pq_codec_err(err) }
			if !math.is_finite(v) {
				return errors.new_literal(err_corrupt, .corrupt, 'SRBQ centroid contains non-finite value')
			}
		}
	}
	mut seen_ids := []u32{len: count, cap: count}
	mut tmp_raw := []f64{}
	if cfg.rerank == .exact_rerank {
		tmp_raw = []f64{len: dim, cap: dim}
	}
	defer {
		unsafe {
			seen_ids.free()
			if tmp_raw.cap > 0 {
				tmp_raw.free()
			}
		}
	}
	rem_bits := d_pad & 63
	last_word_mask := if rem_bits == 0 { max_u64 } else { (u64(1) << u64(rem_bits)) - u64(1) }

	for i in 0 .. count {
		vid_u32 := rd.read_u32() or { return map_pq_codec_err(err) }
		if vid_u32 == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ contains zero VectorId')
		}
		seen_ids[i] = vid_u32
		zn_flag := rd.read_u8() or { return map_pq_codec_err(err) }
		if zn_flag != 0 && zn_flag != 1 {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ invalid zero_norm flag')
		}
		if zn_flag == 1 && !(cfg.metric == .cosine && cfg.zero_norm == .max_distance) {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ zero_norm flag invalid for config')
		}
		mut pop_b := 0
		mut all_zero_codes := true
		for w in 0 .. nw {
			word := rd.read_u64() or { return map_pq_codec_err(err) }
			if w == nw - 1 && (word & ~last_word_mask) != 0 {
				return errors.new_literal(err_corrupt, .corrupt, 'SRBQ code has non-zero unused padding bits')
			}
			if word != 0 {
				all_zero_codes = false
			}
			pop_b += rabitq_popcnt64(word)
		}
		r2 := rd.read_f64() or { return map_pq_codec_err(err) }
		sc := rd.read_f64() or { return map_pq_codec_err(err) }
		sp := rd.read_f64() or { return map_pq_codec_err(err) }
		if !math.is_finite(r2) || r2 < 0.0 || !math.is_finite(sc) || sc < 0.0
			|| !math.is_finite(sp) {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ contains non-finite or invalid slot scalar')
		}
		expected_sp := f64(2 * pop_b - d_pad)
		if sp != expected_sp {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ signed_pop disagrees with code popcount')
		}
		if sc == 0.0 {
			if r2 != 0.0 || !all_zero_codes {
				return errors.new_literal(err_corrupt, .corrupt, 'SRBQ zero-scale slot has non-zero r2 or codes')
			}
		} else if r2 == 0.0 && sc * sc != 0.0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ zero-residual slot has non-underflowed scale')
		}
		if cfg.rerank == .exact_rerank {
			for j in 0 .. dim {
				rv := rd.read_f64() or { return map_pq_codec_err(err) }
				if !math.is_finite(rv) {
					return errors.new_literal(err_corrupt, .corrupt, 'SRBQ exact_rerank vector contains non-finite value')
				}
				tmp_raw[j] = rv
			}
			if cfg.normalize == .l2_normalize || cfg.metric == .cosine {
				rn := numeric.norm_l2(tmp_raw, .reject) or {
					errors.destroy_error(err)
					return errors.new_literal(err_corrupt, .corrupt, 'SRBQ exact_rerank vector norm invalid')
				}
				if !math.is_finite(rn) {
					return errors.new_literal(err_corrupt, .corrupt, 'SRBQ exact_rerank vector norm non-finite')
				}
				if rn == 0.0 {
					if !(cfg.metric == .cosine && cfg.zero_norm == .max_distance && zn_flag == 1) {
						return errors.new_literal(err_corrupt, .corrupt, 'SRBQ zero_norm flag disagrees with raw vector norm')
					}
				} else {
					if zn_flag == 1 {
						return errors.new_literal(err_corrupt, .corrupt, 'SRBQ zero_norm flag disagrees with raw vector norm')
					}
					if cfg.normalize == .l2_normalize && math.abs(rn - 1.0) > 1e-4 {
						return errors.new_literal(err_corrupt, .corrupt, 'SRBQ exact_rerank vector is not unit-normalized')
					}
				}
			}
		}
	}
	seen_ids.sort()
	for i := 1; i < count; i++ {
		if seen_ids[i] == seen_ids[i - 1] {
			return errors.new_literal(err_corrupt, .corrupt, 'SRBQ contains duplicate VectorId')
		}
	}
	rd.seek(saved_pos) or { return map_pq_codec_err(err) }

	mut st := new_rabitq_state(cfg)!
	st.update_aggregate_lease(total_mem) or {
		free_rabitq_state(mut st)
		return err
	}
	if is_trained {
		mut cent := []f64{len: dim, cap: dim}
		for j in 0 .. dim {
			cent[j] = rd.read_f64() or {
				unsafe { cent.free() }
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
		}
		st.centroid = cent
		st.trained = true
	}
	if count > 0 {
		st.ensure_slot_cap(count) or {
			free_rabitq_state(mut st)
			return err
		}
		for slot in 0 .. count {
			vid := rd.read_u32() or {
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
			zn_flag := rd.read_u8() or {
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
			w_base := slot * nw
			for w in 0 .. nw {
				st.codes[w_base + w] = rd.read_u64() or {
					free_rabitq_state(mut st)
					return map_pq_codec_err(err)
				}
			}
			st.slot_r2[slot] = rd.read_f64() or {
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
			st.slot_scale[slot] = rd.read_f64() or {
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
			st.slot_signed_pop[slot] = rd.read_f64() or {
				free_rabitq_state(mut st)
				return map_pq_codec_err(err)
			}
			if cfg.rerank == .exact_rerank {
				r_base := slot * dim
				for j in 0 .. dim {
					st.raw_vectors[r_base + j] = rd.read_f64() or {
						free_rabitq_state(mut st)
						return map_pq_codec_err(err)
					}
				}
			}
			st.slot_ids[slot] = vid
			st.slot_zero_norm[slot] = zn_flag
			st.live_count++
			st.id_to_slot.set(u64(vid), slot) or {
				errors.destroy_error(err)
				free_rabitq_state(mut st)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ id map capacity exceeded')
			}
			added_bm := st.live_bitmap.add(vid) or {
				errors.destroy_error(err)
				free_rabitq_state(mut st)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SRBQ max_containers exceeded')
			}
			if added_bm {
				pq_record_bitmap_add(mut st.live_containers, vid) or {
					free_rabitq_state(mut st)
					return err
				}
			}
		}
	}
	return RabitqIndex{
		state:       st
		initialized: true
	}
}

// save_to_store persists r into st under key at durability, returning commit_ts.
pub fn (r &RabitqIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	if r.state.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	check_pq_ctx(ctx)!
	data := r.encode_bytes()!
	defer {
		unsafe { data.free() }
	}
	mut tx := st.begin(ctx, storage.TxOptions{
		access:     .read_write
		isolation:  .snapshot_isolation
		durability: durability
	}) or { return map_pq_store_err(err) }
	defer {
		tx.destroy()
	}
	tx.put(key, data) or { return map_pq_store_err(err) }
	ts := tx.commit() or { return map_pq_store_err(err) }
	return ts
}

// load_rabitq_from_store reads and validates an SRBQ snapshot from st under key against cfg.
pub fn load_rabitq_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg RabitqConfig) !RabitqIndex {
	cfg.validate()!
	check_pq_ctx(ctx)!
	mut tx := st.begin(ctx, storage.TxOptions{
		access:     .read_only
		isolation:  .snapshot_isolation
		durability: .memory_only
	}) or { return map_pq_store_err(err) }
	defer {
		tx.destroy()
	}
	mut gr := tx.get(key) or { return map_pq_store_err(err) }
	defer {
		gr.destroy()
	}
	if !gr.is_found() {
		return errors.new_literal(err_not_found, .not_found, 'SRBQ snapshot key not found in store')
	}
	view := gr.value_view()
	mut raw := []u8{len: view.len, cap: view.len}
	defer {
		unsafe { raw.free() }
	}
	for i in 0 .. view.len {
		raw[i] = view[i]
	}
	tx.rollback() or { errors.destroy_error(err) }
	return decode_rabitq_bytes(raw, cfg)
}
