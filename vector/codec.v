module vector

import base.context as bctx
import base.errors
import codec
import kernels.numeric
import math
import storage
import storage.pages

fn vector_codec_limits(max_bytes u64) codec.Limits {
	lim := if max_bytes < 1024 { u64(1024) } else { max_bytes }
	return codec.Limits{
		max_frame_bytes:   lim
		max_nesting_depth: 8
		max_elements:      16777216
		max_string_bytes:  65536
	}
}

fn map_codec_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == codec.err_limit_exceeded || code == codec.err_buffer_too_small {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'vector codec size limit exceeded')
	}
	return errors.new_literal(err_corrupt, .corrupt, 'corrupt vector binary payload')
}

fn wrap_payload_in_frame(payload []u8) ![]u8 {
	total := codec.frame_header_bytes + payload.len + codec.frame_checksum_bytes
	limits := vector_codec_limits(u64(total))
	mut out := []u8{len: total, cap: total}
	mut ok := false
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	written := codec.encode_frame_into(mut out, payload, .crc32c, limits) or {
		return map_codec_err(err)
	}
	if written != total {
		return errors.new_literal(err_corrupt, .corrupt, 'unexpected encoded frame length')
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

fn put_i32_le(mut buf []u8, pos int, v i32) {
	put_u32_le(mut buf, pos, u32(v))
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

// encode_bytes serializes idx as a CRC32C-framed SVFL binary snapshot (caller owns returned []u8).
pub fn (idx &FlatIndex) encode_bytes() ![]u8 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	dim := st.cfg.dim
	payload_len := 19 + st.live_count * (4 + dim * 8)
	mut payload := []u8{len: payload_len, cap: payload_len}
	payload[0] = flat_magic[0]
	payload[1] = flat_magic[1]
	payload[2] = flat_magic[2]
	payload[3] = flat_magic[3]
	put_u16_le(mut payload, 4, vector_format_version)
	put_u32_le(mut payload, 6, u32(dim))
	payload[10] = u8(st.cfg.metric)
	payload[11] = u8(st.cfg.fp_mode)
	payload[12] = u8(st.cfg.normalize)
	payload[13] = u8(st.cfg.zero_norm)
	payload[14] = u8(st.cfg.tie_break)
	put_u32_le(mut payload, 15, u32(st.live_count))
	mut pos := 19
	for slot in 0 .. st.live_count {
		put_u32_le(mut payload, pos, u32(st.slot_ids[slot]))
		pos += 4
		base := slot * dim
		for d in 0 .. dim {
			put_u64_le(mut payload, pos, math.f64_bits(st.vectors[base + d]))
			pos += 8
		}
	}
	out := wrap_payload_in_frame(payload) or {
		unsafe { payload.free() }
		return err
	}
	unsafe { payload.free() }
	return out
}

fn check_decoded_vec_norm(vec []f64, norm_pol NormalizeInputPolicy, metric MetricKind, zero_norm ZeroNormPolicy) !f64 {
	if norm_pol != .l2_normalize {
		if metric == .cosine && zero_norm == .reject {
			norm := numeric.norm_l2(vec, .reject) or { return map_numeric_err(err) }
			if !math.is_finite(norm) {
				return errors.new_literal(err_corrupt, .corrupt, 'decoded vector has non-finite norm')
			}
			if norm == 0.0 {
				return errors.new_literal(err_corrupt, .corrupt, 'decoded zero-norm vector under cosine reject policy')
			}
			return norm
		}
		return 0.0
	}
	norm := numeric.norm_l2(vec, .reject) or { return map_numeric_err(err) }
	if !math.is_finite(norm) {
		return errors.new_literal(err_corrupt, .corrupt, 'decoded vector has non-finite norm')
	}
	if norm == 0.0 {
		if metric == .cosine && zero_norm == .max_distance {
			return 0.0
		}
		return errors.new_literal(err_corrupt, .corrupt, 'decoded zero-norm vector under l2_normalize')
	}
	if math.abs(norm - 1.0) > 1e-4 {
		return errors.new_literal(err_corrupt, .corrupt, 'decoded vector is not unit-normalized')
	}
	return norm
}

fn populate_flat_state(mut r codec.Reader, mut st FlatState, count int, dim int) ! {
	if count > 0 {
		st.ensure_slot_cap(count)!
		st.update_aggregate_lease(u64(count) * flat_entry_bytes(dim))!
	}
	for slot in 0 .. count {
		vid := VectorId(r.read_u32() or { return map_codec_err(err) })
		base := slot * dim
		for d in 0 .. dim {
			st.vectors[base + d] = r.read_f64() or { return map_codec_err(err) }
		}
		st.slot_ids[slot] = vid
		st.live_count++
		st.id_to_slot.set(u64(vid), slot) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SVFL id map capacity exceeded')
		}
		added_bm := st.live_bitmap.add(u32(vid)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SVFL max_containers exceeded')
		}
		if added_bm {
			record_bitmap_add(mut st.live_containers, u32(vid))!
		}
	}
}

// decode_flat_bytes validates and decodes an SVFL snapshot against cfg.
pub fn decode_flat_bytes(raw []u8, cfg FlatConfig) !FlatIndex {
	cfg.validate()!
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SVFL frame')
	}
	limits := vector_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_codec_err(err) }
	if consumed != raw.len || !frame.checksum_verified {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing bytes or unverified CRC32C in SVFL frame')
	}
	mut r := codec.new_reader(frame.payload, .little, limits) or { return map_codec_err(err) }
	m0 := r.read_u8() or { return map_codec_err(err) }
	m1 := r.read_u8() or { return map_codec_err(err) }
	m2 := r.read_u8() or { return map_codec_err(err) }
	m3 := r.read_u8() or { return map_codec_err(err) }
	if m0 != flat_magic[0] || m1 != flat_magic[1] || m2 != flat_magic[2] || m3 != flat_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SVFL magic')
	}
	ver := r.read_u16() or { return map_codec_err(err) }
	if ver != vector_format_version {
		return errors.new_literal(err_corrupt, .corrupt, 'unsupported SVFL version')
	}
	dim_u32 := r.read_u32() or { return map_codec_err(err) }
	metric_u8 := r.read_u8() or { return map_codec_err(err) }
	fp_u8 := r.read_u8() or { return map_codec_err(err) }
	norm_u8 := r.read_u8() or { return map_codec_err(err) }
	zn_u8 := r.read_u8() or { return map_codec_err(err) }
	tb_u8 := r.read_u8() or { return map_codec_err(err) }
	if int(dim_u32) != cfg.dim || metric_u8 != u8(cfg.metric) || fp_u8 != u8(cfg.fp_mode)
		|| norm_u8 != u8(cfg.normalize) || zn_u8 != u8(cfg.zero_norm)
		|| tb_u8 != u8(cfg.tie_break) {
		return errors.new_literal(err_corrupt, .corrupt, 'SVFL header does not match FlatConfig')
	}
	count_u32 := r.read_u32() or { return map_codec_err(err) }
	if u64(count_u32) > u64(cfg.max_vectors) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SVFL count exceeds max_vectors')
	}
	count := int(count_u32)
	dim := cfg.dim
	if u64(count) * flat_entry_bytes(dim) > cfg.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SVFL exceeds memory_budget_bytes')
	}
	per_rec := u64(4) + u64(dim) * u64(8)
	if u64(count) > 0 && per_rec > max_u64 / u64(count) {
		return errors.new_literal(err_corrupt, .corrupt, 'SVFL payload length overflow')
	}
	if u64(r.remaining()) != u64(count) * per_rec {
		return errors.new_literal(err_corrupt, .corrupt, 'SVFL payload length mismatch')
	}
	// Pre-validate all records (non-zero, unique IDs, finite coords, unit-norm) before allocating FlatState.
	saved_pos := r.position()
	mut seen_ids := []u32{len: count, cap: count}
	mut tmp_vec := []f64{len: dim, cap: dim}
	defer {
		unsafe {
			seen_ids.free()
			tmp_vec.free()
		}
	}
	for i in 0 .. count {
		vid_u32 := r.read_u32() or { return map_codec_err(err) }
		if vid_u32 == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SVFL contains zero VectorId')
		}
		seen_ids[i] = vid_u32
		for d in 0 .. dim {
			val := r.read_f64() or { return map_codec_err(err) }
			if !math.is_finite(val) {
				return errors.new_literal(err_corrupt, .corrupt, 'SVFL contains non-finite coordinate')
			}
			tmp_vec[d] = val
		}
		_ = check_decoded_vec_norm(tmp_vec, cfg.normalize, cfg.metric, cfg.zero_norm)!
	}
	seen_ids.sort()
	for i := 1; i < count; i++ {
		if seen_ids[i] == seen_ids[i - 1] {
			return errors.new_literal(err_corrupt, .corrupt, 'SVFL contains duplicate VectorId')
		}
	}
	r.seek(saved_pos) or { return map_codec_err(err) }

	mut st := new_flat_state(cfg)!
	populate_flat_state(mut r, mut st, count, dim) or {
		free_flat_state(mut st)
		return err
	}
	return FlatIndex{
		state:       st
		initialized: true
	}
}

// save_to_store persists idx to st under key at the specified durability tier, returning commit_ts.
pub fn (idx &FlatIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.state.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	data := idx.encode_bytes()!
	defer {
		unsafe { data.free() }
	}
	return write_store_bytes(ctx, mut st, key, data, durability)
}

// load_flat_from_store reads and validates an SVFL snapshot from st under key.
pub fn load_flat_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg FlatConfig) !FlatIndex {
	cfg.validate()!
	raw := read_store_bytes(ctx, mut st, key)!
	defer {
		unsafe { raw.free() }
	}
	return decode_flat_bytes(raw, cfg)
}

// encode_bytes serializes idx as a CRC32C-framed SHNS snapshot (caller owns returned []u8).
pub fn (idx &HnswIndex) encode_bytes() ![]u8 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	dim := st.cfg.dim
	mut adj_ints := 0
	for s in 0 .. st.total_slots {
		for l in 0 .. st.links[s].len {
			adj_ints += 1 + st.links[s][l].len
		}
	}
	payload_len := 36 + st.total_slots * (9 + dim * 8) + adj_ints * 4
	mut payload := []u8{len: payload_len, cap: payload_len}
	payload[0] = hnsw_magic[0]
	payload[1] = hnsw_magic[1]
	payload[2] = hnsw_magic[2]
	payload[3] = hnsw_magic[3]
	put_u16_le(mut payload, 4, vector_format_version)
	put_u32_le(mut payload, 6, u32(dim))
	payload[10] = u8(st.cfg.metric)
	payload[11] = u8(st.cfg.fp_mode)
	payload[12] = u8(st.cfg.normalize)
	payload[13] = u8(st.cfg.zero_norm)
	payload[14] = u8(st.cfg.tie_break)
	payload[15] = u8(st.cfg.neighbor_select)
	put_u32_le(mut payload, 16, u32(st.cfg.m))
	put_u32_le(mut payload, 20, u32(st.cfg.max_levels))
	put_u32_le(mut payload, 24, u32(st.total_slots))
	put_i32_le(mut payload, 28, i32(st.entry_slot))
	put_i32_le(mut payload, 32, i32(st.max_level))
	mut pos := 36
	for s in 0 .. st.total_slots {
		put_u32_le(mut payload, pos, u32(st.slot_ids[s]))
		pos += 4
		payload[pos] = if st.slot_tombstones.contains(u32(s)) { u8(1) } else { u8(0) }
		pos++
		put_i32_le(mut payload, pos, i32(st.slot_levels[s]))
		pos += 4
		base := s * dim
		for d in 0 .. dim {
			put_u64_le(mut payload, pos, math.f64_bits(st.vectors[base + d]))
			pos += 8
		}
		for l in 0 .. st.slot_levels[s] + 1 {
			adj := st.links[s][l]
			put_u32_le(mut payload, pos, u32(adj.len))
			pos += 4
			for nb in adj {
				put_u32_le(mut payload, pos, u32(nb))
				pos += 4
			}
		}
	}
	out := wrap_payload_in_frame(payload) or {
		unsafe { payload.free() }
		return err
	}
	unsafe { payload.free() }
	return out
}

fn decode_hnsw_into(mut r codec.Reader, cfg HnswConfig, total_slots int, entry_slot int, max_level int, mut st HnswState) ! {
	dim := cfg.dim
	if total_slots > 0 {
		st.ensure_slot_cap(total_slots)!
		st.update_aggregate_lease(u64(total_slots) * hnsw_entry_bytes(cfg))!
	}
	mut observed_max_live_level := -1
	for s in 0 .. total_slots {
		vid_u32 := r.read_u32() or { return map_codec_err(err) }
		if vid_u32 == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS contains zero VectorId')
		}
		tomb := r.read_u8() or { return map_codec_err(err) }
		if tomb != 0 && tomb != 1 {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS invalid tombstone flag')
		}
		lvl := int(r.read_i32() or { return map_codec_err(err) })
		if lvl < 0 || lvl >= cfg.max_levels {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS slot level out of bounds')
		}
		if tomb == 0 && lvl > observed_max_live_level {
			observed_max_live_level = lvl
		}
		st.slot_ids[s] = VectorId(vid_u32)
		st.slot_levels[s] = lvl
		st.links[s] = alloc_hnsw_links_for_slot(lvl, cfg.m)
		st.total_slots++

		base := s * dim
		for d in 0 .. dim {
			val := r.read_f64() or { return map_codec_err(err) }
			if !math.is_finite(val) {
				return errors.new_literal(err_corrupt, .corrupt, 'SHNS non-finite coordinate')
			}
			st.vectors[base + d] = val
		}
		vec := unsafe { st.vectors[base..base + dim] }
		if cfg.metric == .cosine && cfg.normalize == .raw && cfg.zero_norm == .max_distance {
			st.slot_norms[s] = hnsw_cosine_norm(vec)!
		} else {
			norm := check_decoded_vec_norm(vec, cfg.normalize, cfg.metric, cfg.zero_norm)!
			if cfg.metric == .cosine {
				st.slot_norms[s] = norm
			}
		}
		for l in 0 .. lvl + 1 {
			m_max := if l == 0 { cfg.m * 2 } else { cfg.m }
			deg_u32 := r.read_u32() or { return map_codec_err(err) }
			if deg_u32 > u32(m_max) {
				return errors.new_literal(err_corrupt, .corrupt, 'SHNS neighbor degree exceeds m_max')
			}
			deg := int(deg_u32)
			for _ in 0 .. deg {
				nb_u32 := r.read_u32() or { return map_codec_err(err) }
				if nb_u32 >= u32(total_slots) {
					return errors.new_literal(err_corrupt, .corrupt, 'SHNS neighbor slot out of bounds')
				}
				st.links[s][l] << int(nb_u32)
			}
		}
		if tomb == 1 {
			added_tomb := st.slot_tombstones.add(u32(s)) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS tombstone container limit exceeded')
			}
			if added_tomb {
				record_bitmap_add(mut st.tomb_containers, u32(s))!
			}
			st.tombstone_count++
		} else {
			if st.live_count >= cfg.max_vectors {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS live_count exceeds max_vectors')
			}
			if st.id_to_slot.contains(u64(vid_u32)) {
				return errors.new_literal(err_corrupt, .corrupt, 'SHNS duplicate live VectorId')
			}
			st.id_to_slot.set(u64(vid_u32), s) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS id map capacity exceeded')
			}
			added_live := st.live_ids.add(vid_u32) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS live_ids container limit exceeded')
			}
			if added_live {
				record_bitmap_add(mut st.live_containers, vid_u32)!
			}
			st.live_count++
		}
	}
	if !r.is_eof() {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing payload bytes in SHNS')
	}
	if total_slots > 0 {
		if st.slot_levels[entry_slot] != max_level
			|| (st.live_count > 0 && observed_max_live_level > max_level) {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS entry_slot or max_level inconsistent with slot levels')
		}
		for s in 0 .. total_slots {
			for l in 0 .. st.slot_levels[s] + 1 {
				for nb in st.links[s][l] {
					if nb < 0 || nb >= total_slots || st.slot_levels[nb] < l {
						return errors.new_literal(err_corrupt, .corrupt, 'SHNS neighbor slot level invariant violated')
					}
				}
			}
		}
	}
	st.entry_slot = entry_slot
	st.max_level = max_level
}

// decode_hnsw_bytes validates and decodes an SHNS snapshot against cfg.
pub fn decode_hnsw_bytes(raw []u8, cfg HnswConfig) !HnswIndex {
	cfg.validate()!
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SHNS frame')
	}
	limits := vector_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_codec_err(err) }
	if consumed != raw.len || !frame.checksum_verified {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing bytes or unverified CRC32C in SHNS frame')
	}
	mut r := codec.new_reader(frame.payload, .little, limits) or { return map_codec_err(err) }
	m0 := r.read_u8() or { return map_codec_err(err) }
	m1 := r.read_u8() or { return map_codec_err(err) }
	m2 := r.read_u8() or { return map_codec_err(err) }
	m3 := r.read_u8() or { return map_codec_err(err) }
	if m0 != hnsw_magic[0] || m1 != hnsw_magic[1] || m2 != hnsw_magic[2] || m3 != hnsw_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SHNS magic')
	}
	ver := r.read_u16() or { return map_codec_err(err) }
	if ver != vector_format_version {
		return errors.new_literal(err_corrupt, .corrupt, 'unsupported SHNS version')
	}
	dim_u32 := r.read_u32() or { return map_codec_err(err) }
	metric_u8 := r.read_u8() or { return map_codec_err(err) }
	fp_u8 := r.read_u8() or { return map_codec_err(err) }
	norm_u8 := r.read_u8() or { return map_codec_err(err) }
	zn_u8 := r.read_u8() or { return map_codec_err(err) }
	tb_u8 := r.read_u8() or { return map_codec_err(err) }
	ns_u8 := r.read_u8() or { return map_codec_err(err) }
	m_u32 := r.read_u32() or { return map_codec_err(err) }
	max_lvls_u32 := r.read_u32() or { return map_codec_err(err) }
	if int(dim_u32) != cfg.dim || metric_u8 != u8(cfg.metric) || fp_u8 != u8(cfg.fp_mode)
		|| norm_u8 != u8(cfg.normalize) || zn_u8 != u8(cfg.zero_norm)
		|| tb_u8 != u8(cfg.tie_break) || ns_u8 != u8(cfg.neighbor_select)
		|| int(m_u32) != cfg.m || int(max_lvls_u32) != cfg.max_levels {
		return errors.new_literal(err_corrupt, .corrupt, 'SHNS header does not match HnswConfig')
	}
	slots_u32 := r.read_u32() or { return map_codec_err(err) }
	if u64(slots_u32) > u64(cfg.max_slots) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS slots exceed max_slots')
	}
	total_slots := int(slots_u32)
	entry_slot := int(r.read_i32() or { return map_codec_err(err) })
	max_level := int(r.read_i32() or { return map_codec_err(err) })
	if total_slots == 0 {
		if entry_slot != -1 || max_level != -1 {
			return errors.new_literal(err_corrupt, .corrupt, 'empty SHNS has invalid entry_slot or max_level')
		}
	} else {
		if entry_slot < 0 || entry_slot >= total_slots || max_level < 0
			|| max_level >= cfg.max_levels {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS entry_slot or max_level out of bounds')
		}
		min_slot_bytes := u64(13) + u64(cfg.dim) * u64(8)
		if u64(total_slots) > u64(r.remaining()) / min_slot_bytes {
			return errors.new_literal(err_corrupt, .corrupt, 'SHNS slot count exceeds payload length')
		}
		entry_b := hnsw_entry_bytes(cfg)
		if u64(total_slots) > cfg.memory_budget_bytes / entry_b {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SHNS exceeds memory_budget_bytes')
		}
	}

	mut st := new_hnsw_state(cfg)!
	decode_hnsw_into(mut r, cfg, total_slots, entry_slot, max_level, mut st) or {
		free_hnsw_state(mut st)
		return err
	}
	return HnswIndex{
		state:       st
		initialized: true
	}
}

// save_to_store persists idx to st under key at durability, returning commit_ts.
pub fn (idx &HnswIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	data := idx.encode_bytes()!
	defer {
		unsafe { data.free() }
	}
	return write_store_bytes(ctx, mut st, key, data, durability)
}

// load_hnsw_from_store loads and validates an SHNS snapshot from st under key.
pub fn load_hnsw_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HnswConfig) !HnswIndex {
	cfg.validate()!
	raw := read_store_bytes(ctx, mut st, key)!
	defer {
		unsafe { raw.free() }
	}
	return decode_hnsw_bytes(raw, cfg)
}
