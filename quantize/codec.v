module quantize

import base.context as bctx
import base.errors
import codec
import math
import storage
import storage.pages

fn pq_codec_limits(max_bytes u64) codec.Limits {
	lim := if max_bytes < 1024 { u64(1024) } else { max_bytes }
	return codec.Limits{
		max_frame_bytes:   lim
		max_nesting_depth: 8
		max_elements:      16777216
		max_string_bytes:  65536
	}
}

fn map_pq_codec_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == codec.err_limit_exceeded || code == codec.err_buffer_too_small {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq codec size limit exceeded')
	}
	return errors.new_literal(err_corrupt, .corrupt, 'corrupt SPQX binary payload')
}

fn wrap_pq_frame(payload []u8) ![]u8 {
	total := codec.frame_header_bytes + payload.len + codec.frame_checksum_bytes
	limits := pq_codec_limits(u64(total))
	mut out := []u8{len: total, cap: total}
	mut ok := false
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	written := codec.encode_frame_into(mut out, payload, .crc32c, limits) or {
		return map_pq_codec_err(err)
	}
	if written != total {
		return errors.new_literal(err_corrupt, .corrupt, 'unexpected SPQX encoded frame length')
	}
	ok = true
	return out
}

fn put_u16_le(mut buf []u8, pos int, v u16) {
	buf[pos] = u8(v)
	buf[pos + 1] = u8(v >> 8)
}

fn put_u32_le(mut buf []u8, pos int, v u32) {
	buf[pos] = u8(v)
	buf[pos + 1] = u8(v >> 8)
	buf[pos + 2] = u8(v >> 16)
	buf[pos + 3] = u8(v >> 24)
}

fn put_u64_le(mut buf []u8, pos int, v u64) {
	buf[pos] = u8(v)
	buf[pos + 1] = u8(v >> 8)
	buf[pos + 2] = u8(v >> 16)
	buf[pos + 3] = u8(v >> 24)
	buf[pos + 4] = u8(v >> 32)
	buf[pos + 5] = u8(v >> 40)
	buf[pos + 6] = u8(v >> 48)
	buf[pos + 7] = u8(v >> 56)
}

// encode_bytes serializes trained codebook and codes as a CRC32C-framed SPQX payload.
pub fn (q &QuantizedIndex) encode_bytes() ![]u8 {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	subspaces := st.cfg.subspaces
	cb_elems := if st.trained { st.cfg.centroids_per_subspace * st.cfg.dim } else { 0 }
	payload_len := 28 + cb_elems * 8 + st.live_count * (5 + subspaces)
	mut payload := []u8{len: payload_len, cap: payload_len}
	payload[0] = pq_magic[0]
	payload[1] = pq_magic[1]
	payload[2] = pq_magic[2]
	payload[3] = pq_magic[3]
	put_u16_le(mut payload, 4, quantize_format_version)
	put_u32_le(mut payload, 6, u32(st.cfg.dim))
	put_u32_le(mut payload, 10, u32(st.cfg.subspaces))
	put_u32_le(mut payload, 14, u32(st.cfg.centroids_per_subspace))
	payload[18] = u8(st.cfg.metric)
	payload[19] = u8(st.cfg.fp_mode)
	payload[20] = u8(st.cfg.normalize)
	payload[21] = u8(st.cfg.zero_norm)
	payload[22] = u8(st.cfg.tie_break)
	payload[23] = if st.trained { u8(1) } else { u8(0) }
	put_u32_le(mut payload, 24, u32(st.live_count))
	mut pos := 28
	if st.trained {
		for i in 0 .. cb_elems {
			put_u64_le(mut payload, pos, math.f64_bits(st.codebook[i]))
			pos += 8
		}
	}
	for slot in 0 .. st.live_count {
		put_u32_le(mut payload, pos, u32(st.slot_ids[slot]))
		pos += 4
		payload[pos] = st.slot_zero_norm[slot]
		pos++
		base := slot * subspaces
		for s in 0 .. subspaces {
			payload[pos + s] = st.codes[base + s]
		}
		pos += subspaces
	}
	out := wrap_pq_frame(payload) or {
		unsafe { payload.free() }
		return err
	}
	unsafe { payload.free() }
	return out
}

// decode_bytes validates and restores an SPQX snapshot against cfg.
pub fn decode_bytes(raw []u8, cfg PqConfig) !QuantizedIndex {
	cfg.validate()!
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SPQX frame')
	}
	limits := pq_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_pq_codec_err(err) }
	if consumed != raw.len || !frame.checksum_verified {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing bytes or unverified CRC32C in SPQX frame')
	}
	mut r := codec.new_reader(frame.payload, .little, limits) or { return map_pq_codec_err(err) }
	m0 := r.read_u8() or { return map_pq_codec_err(err) }
	m1 := r.read_u8() or { return map_pq_codec_err(err) }
	m2 := r.read_u8() or { return map_pq_codec_err(err) }
	m3 := r.read_u8() or { return map_pq_codec_err(err) }
	if m0 != pq_magic[0] || m1 != pq_magic[1] || m2 != pq_magic[2] || m3 != pq_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SPQX magic')
	}
	ver := r.read_u16() or { return map_pq_codec_err(err) }
	if ver != quantize_format_version {
		return errors.new_literal(err_corrupt, .corrupt, 'unsupported SPQX version')
	}
	dim_u32 := r.read_u32() or { return map_pq_codec_err(err) }
	sub_u32 := r.read_u32() or { return map_pq_codec_err(err) }
	cent_u32 := r.read_u32() or { return map_pq_codec_err(err) }
	metric_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	fp_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	norm_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	zn_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	tb_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	if int(dim_u32) != cfg.dim || int(sub_u32) != cfg.subspaces
		|| int(cent_u32) != cfg.centroids_per_subspace || metric_u8 != u8(cfg.metric)
		|| fp_u8 != u8(cfg.fp_mode) || norm_u8 != u8(cfg.normalize) || zn_u8 != u8(cfg.zero_norm)
		|| tb_u8 != u8(cfg.tie_break) {
		return errors.new_literal(err_corrupt, .corrupt, 'SPQX header does not match PqConfig')
	}
	trained_u8 := r.read_u8() or { return map_pq_codec_err(err) }
	if trained_u8 != 0 && trained_u8 != 1 {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SPQX trained flag')
	}
	is_trained := trained_u8 == 1
	count_u32 := r.read_u32() or { return map_pq_codec_err(err) }
	if !is_trained && count_u32 > 0 {
		return errors.new_literal(err_corrupt, .corrupt, 'untrained SPQX snapshot cannot contain vectors')
	}
	if u64(count_u32) > u64(cfg.max_vectors) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SPQX count exceeds max_vectors')
	}
	count := int(count_u32)
	subspaces := cfg.subspaces
	cb_elems := if is_trained { cfg.centroids_per_subspace * cfg.dim } else { 0 }
	cb_rem_u64 := u64(cb_elems) * u64(8)
	per_rec_u64 := u64(5) + u64(subspaces)
	if u64(count) > 0 && per_rec_u64 > (max_u64 - cb_rem_u64) / u64(count) {
		return errors.new_literal(err_corrupt, .corrupt, 'SPQX payload length overflow')
	}
	expected_rem_u64 := cb_rem_u64 + u64(count) * per_rec_u64
	if u64(r.remaining()) != expected_rem_u64 {
		return errors.new_literal(err_corrupt, .corrupt, 'SPQX payload length mismatch')
	}
	cb_bytes := if is_trained { pq_codebook_bytes(cfg) } else { u64(0) }
	total_mem := cb_bytes + u64(count) * pq_entry_bytes(subspaces)
	if total_mem > cfg.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SPQX exceeds memory_budget_bytes')
	}

	// Pre-validate codebook and all slot records before constructing QuantizedIndex.
	saved_pos := r.position()
	for _ in 0 .. cb_elems {
		val := r.read_f64() or { return map_pq_codec_err(err) }
		if !math.is_finite(val) {
			return errors.new_literal(err_corrupt, .corrupt, 'SPQX codebook contains non-finite value')
		}
	}
	mut seen_ids := []u32{len: count, cap: count}
	defer {
		unsafe { seen_ids.free() }
	}
	for i in 0 .. count {
		vid_u32 := r.read_u32() or { return map_pq_codec_err(err) }
		if vid_u32 == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SPQX contains zero VectorId')
		}
		seen_ids[i] = vid_u32
		zn_flag := r.read_u8() or { return map_pq_codec_err(err) }
		if zn_flag != 0 && zn_flag != 1 {
			return errors.new_literal(err_corrupt, .corrupt, 'SPQX contains invalid zero_norm flag')
		}
		if zn_flag == 1 && !(cfg.metric == .cosine && cfg.zero_norm == .max_distance) {
			return errors.new_literal(err_corrupt, .corrupt, 'SPQX zero_norm flag invalid for config')
		}
		for _ in 0 .. subspaces {
			code_byte := r.read_u8() or { return map_pq_codec_err(err) }
			if int(code_byte) >= cfg.centroids_per_subspace {
				return errors.new_literal(err_corrupt, .corrupt, 'SPQX contains out-of-range centroid code')
			}
		}
	}
	seen_ids.sort()
	for i := 1; i < count; i++ {
		if seen_ids[i] == seen_ids[i - 1] {
			return errors.new_literal(err_corrupt, .corrupt, 'SPQX contains duplicate VectorId')
		}
	}
	r.seek(saved_pos) or { return map_pq_codec_err(err) }

	mut st := new_quantized_state(cfg)!
	st.update_aggregate_lease(total_mem) or {
		free_quantized_state(mut st)
		return err
	}
	if is_trained {
		mut cb := []f64{len: cb_elems, cap: cb_elems}
		for i in 0 .. cb_elems {
			cb[i] = r.read_f64() or {
				unsafe { cb.free() }
				free_quantized_state(mut st)
				return err
			}
		}
		st.codebook = cb
		st.trained = true
	}
	if count > 0 {
		st.ensure_slot_cap(count) or {
			free_quantized_state(mut st)
			return err
		}
		for slot in 0 .. count {
			vid := r.read_u32() or {
				free_quantized_state(mut st)
				return err
			}
			zn_flag := r.read_u8() or {
				free_quantized_state(mut st)
				return err
			}
			base := slot * subspaces
			for s in 0 .. subspaces {
				st.codes[base + s] = r.read_u8() or {
					free_quantized_state(mut st)
					return err
				}
			}
			st.slot_ids[slot] = vid
			st.slot_zero_norm[slot] = zn_flag
			st.live_count++
			st.id_to_slot.set(u64(vid), slot) or {
				errors.destroy_error(err)
				free_quantized_state(mut st)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SPQX id map capacity exceeded')
			}
			added_bm := st.live_bitmap.add(vid) or {
				errors.destroy_error(err)
				free_quantized_state(mut st)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SPQX max_containers exceeded')
			}
			if added_bm {
				pq_record_bitmap_add(mut st.live_containers, vid) or {
					free_quantized_state(mut st)
					return err
				}
			}
		}
	}
	return QuantizedIndex{
		state:       st
		initialized: true
	}
}

fn map_pq_store_err(e IError) IError {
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

// save_to_store persists q into st under key at durability, returning commit_ts.
pub fn (q &QuantizedIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	if q.state.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	check_pq_ctx(ctx)!
	data := q.encode_bytes()!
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

// load_from_store reads and validates an SPQX snapshot from st under key against cfg.
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg PqConfig) !QuantizedIndex {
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
		return errors.new_literal(err_not_found, .not_found, 'SPQX snapshot key not found in store')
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
	return decode_bytes(raw, cfg)
}
