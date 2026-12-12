module search

import base.context as bctx
import base.errors
import codec
import collections.bitset
import search.fulltext
import search.vector
import storage
import storage.pages
import sync

fn hybrid_codec_limits(max_bytes u64) codec.Limits {
	lim := if max_bytes < 4096 { u64(4096) } else { max_bytes }
	return codec.Limits{
		max_frame_bytes:   lim
		max_nesting_depth: 8
		max_elements:      16777216
		max_string_bytes:  1048576
	}
}

fn map_codec_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == codec.err_limit_exceeded || code == codec.err_buffer_too_small {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hybrid codec size limit exceeded')
	}
	return errors.new_literal(err_corrupt, .corrupt, 'corrupt SHYB binary payload')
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

fn read_u16_le(buf []u8, pos int) u16 {
	return u16(buf[pos]) | (u16(buf[pos + 1]) << 8)
}

fn read_u32_le(buf []u8, pos int) u32 {
	return u32(buf[pos]) | (u32(buf[pos + 1]) << 8) | (u32(buf[pos + 2]) << 16) | (u32(buf[pos + 3]) << 24)
}

fn read_u64_le(buf []u8, pos int) u64 {
	return u64(buf[pos]) | (u64(buf[pos + 1]) << 8) | (u64(buf[pos + 2]) << 16) | (u64(buf[pos + 3]) << 24) | (u64(buf[pos + 4]) << 32) | (u64(buf[pos + 5]) << 40) | (u64(buf[pos + 6]) << 48) | (u64(buf[pos + 7]) << 56)
}

fn encode_hybrid_bytes(h &HybridIndex) ![]u8 {
	if !h.initialized || h.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	mut st := h.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hybrid index is closed')
	}
	ft_raw := st.ft.encode_bytes()!
	defer {
		unsafe {
			ft_raw.free()
		}
	}
	vec_raw := if st.backend == .flat_exact {
		st.flat.encode_bytes()!
	} else {
		st.hnsw.encode_bytes()!
	}
	defer {
		unsafe {
			vec_raw.free()
		}
	}
	payload_len := 23 + ft_raw.len + vec_raw.len
	mut payload := []u8{len: payload_len, cap: payload_len}
	defer {
		unsafe {
			payload.free()
		}
	}
	payload[0] = hybrid_magic[0]
	payload[1] = hybrid_magic[1]
	payload[2] = hybrid_magic[2]
	payload[3] = hybrid_magic[3]
	put_u16_le(mut payload, 4, hybrid_format_version)
	payload[6] = u8(st.backend)
	put_u64_le(mut payload, 7, st.rev)
	put_u32_le(mut payload, 15, u32(ft_raw.len))
	put_u32_le(mut payload, 19, u32(vec_raw.len))
	mut pos := 23
	for i in 0 .. ft_raw.len {
		payload[pos + i] = ft_raw[i]
	}
	pos += ft_raw.len
	for i in 0 .. vec_raw.len {
		payload[pos + i] = vec_raw[i]
	}

	total := codec.frame_header_bytes + payload.len + codec.frame_checksum_bytes
	limits := hybrid_codec_limits(u64(total))
	mut out := []u8{len: total, cap: total}
	mut ok := false
	defer {
		if !ok {
			unsafe {
				out.free()
			}
		}
	}
	written := codec.encode_frame_into(mut out, payload, .crc32c, limits) or {
		return map_codec_err(err)
	}
	if written != total {
		return errors.new_literal(err_corrupt, .corrupt, 'unexpected SHYB frame length')
	}
	ok = true
	return out
}

fn decode_hybrid_bytes_impl(raw []u8, cfg HybridConfig) !HybridIndex {
	cfg.validate()!
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SHYB frame')
	}
	limits := hybrid_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_codec_err(err) }
	if consumed != raw.len || !frame.checksum_verified {
		return errors.new_literal(err_corrupt, .corrupt, 'trailing bytes or unverified CRC32C in SHYB frame')
	}
	p := frame.payload
	if p.len < 23 {
		return errors.new_literal(err_corrupt, .corrupt, 'truncated SHYB header')
	}
	if p[0] != hybrid_magic[0] || p[1] != hybrid_magic[1] || p[2] != hybrid_magic[2]
		|| p[3] != hybrid_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SHYB magic')
	}
	ver := read_u16_le(p, 4)
	if ver != hybrid_format_version {
		return errors.new_literal(err_corrupt, .corrupt, 'unsupported SHYB version')
	}
	if p[6] != u8(cfg.vector_backend) {
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB vector backend mismatch')
	}
	rev := read_u64_le(p, 7)
	ft_len_u := read_u32_le(p, 15)
	vec_len_u := read_u32_le(p, 19)
	if u64(23) + u64(ft_len_u) + u64(vec_len_u) != u64(p.len) {
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB child payload lengths mismatch')
	}
	ft_len := int(ft_len_u)
	ft_raw := p[23..23 + ft_len]
	vec_raw := p[23 + ft_len..p.len]

	mut ft := fulltext.decode_bytes(ft_raw, cfg.fulltext)!
	mut flat := vector.FlatIndex{}
	mut hnsw := vector.HnswIndex{}
	if cfg.vector_backend == .flat_exact {
		if fl := vector.decode_flat_bytes(vec_raw, cfg.flat) {
			flat = fl
		} else {
			ft.destroy()
			return err
		}
	} else {
		if hn := vector.decode_hnsw_bytes(vec_raw, cfg.hnsw) {
			hnsw = hn
		} else {
			ft.destroy()
			return err
		}
	}

	vec_cnt := if cfg.vector_backend == .flat_exact { flat.len() } else { hnsw.len() }
	if ft.doc_count() != vec_cnt {
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB child index document counts diverged')
	}
	ft_limits := hybrid_codec_limits(u64(ft_raw.len))
	ft_frame, _ := codec.decode_frame(ft_raw, .crc32c, ft_limits) or {
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return map_codec_err(err)
	}
	fp := ft_frame.payload
	if fp.len < 43 {
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB child SFTS header truncated')
	}
	live_cnt := int(read_u32_le(fp, 31))
	if live_cnt != ft.doc_count() || u64(43) + u64(live_cnt) * 8 > u64(fp.len) {
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB child SFTS doc table corrupt')
	}

	vec_mc := if cfg.vector_backend == .flat_exact {
		cfg.flat.max_containers
	} else {
		cfg.hnsw.max_containers
	}
	mc := if cfg.fulltext.max_containers > vec_mc {
		cfg.fulltext.max_containers
	} else {
		vec_mc
	}
	mut live_ids := bitset.Bitmap{}
	if bm := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: mc
	}) {
		live_ids = bm
	} else {
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return err
	}
	mut live_containers := []u16{}
	unsafe {
		live_containers.flags.set(.noslices)
	}
	for i in 0 .. live_cnt {
		did := read_u32_le(fp, 43 + i * 8)
		if did == 0 {
			live_ids.destroy()
			unsafe {
				if live_containers.cap > 0 {
					live_containers.free()
				}
			}
			if cfg.vector_backend == .flat_exact {
				flat.destroy()
			} else {
				hnsw.destroy()
			}
			ft.destroy()
			return errors.new_literal(err_corrupt, .corrupt, 'SHYB child contains invalid zero ID')
		}
		present := if cfg.vector_backend == .flat_exact {
			flat.contains(vector.VectorId(did))
		} else {
			hnsw.contains(vector.VectorId(did))
		}
		if !present {
			live_ids.destroy()
			unsafe {
				if live_containers.cap > 0 {
					live_containers.free()
				}
			}
			if cfg.vector_backend == .flat_exact {
				flat.destroy()
			} else {
				hnsw.destroy()
			}
			ft.destroy()
			return errors.new_literal(err_corrupt, .corrupt, 'SHYB child ID sets diverged')
		}
		if _ := bitmap_add_live_id(mut live_ids, mut live_containers, did) {
		} else {
			live_ids.destroy()
			unsafe {
				if live_containers.cap > 0 {
					live_containers.free()
				}
			}
			if cfg.vector_backend == .flat_exact {
				flat.destroy()
			} else {
				hnsw.destroy()
			}
			ft.destroy()
			return err
		}
	}
	if int(live_ids.cardinality()) != live_cnt {
		live_ids.destroy()
		unsafe {
			if live_containers.cap > 0 {
				live_containers.free()
			}
		}
		if cfg.vector_backend == .flat_exact {
			flat.destroy()
		} else {
			hnsw.destroy()
		}
		ft.destroy()
		return errors.new_literal(err_corrupt, .corrupt, 'SHYB child duplicate live IDs')
	}

	mtx := sync.new_mutex()
	st := &HybridState{
		mtx:                 mtx
		refs:                1
		closed:              false
		backend:             cfg.vector_backend
		ft:                  ft
		flat:                flat
		hnsw:                hnsw
		fusion:              cfg.fusion
		live_ids:            live_ids
		live_containers:     live_containers
		live_max_containers: mc
		rev:                 rev
	}
	return HybridIndex{
		state:       st
		initialized: true
	}
}

fn save_hybrid_to_store(h &HybridIndex, ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !h.initialized || h.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hybrid index is uninitialized')
	}
	check_ctx(ctx)!
	raw := encode_hybrid_bytes(h)!
	defer {
		unsafe {
			raw.free()
		}
	}
	mut tx := st.begin(ctx, storage.TxOptions{
		access:     .read_write
		isolation:  .snapshot_isolation
		durability: durability
	}) or { return map_store_err(err) }
	defer {
		tx.destroy()
	}
	tx.put(key, raw) or { return map_store_err(err) }
	ts := tx.commit() or { return map_store_err(err) }
	return ts
}

fn load_hybrid_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HybridConfig) !HybridIndex {
	cfg.validate()!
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
		return errors.new_literal(err_not_found, .not_found, 'hybrid snapshot key not found in store')
	}
	view := gr.value_view()
	mut raw := []u8{len: view.len, cap: view.len}
	defer {
		unsafe {
			raw.free()
		}
	}
	for i in 0 .. view.len {
		raw[i] = view[i]
	}
	tx.rollback() or { errors.destroy_error(err) }
	return decode_hybrid_bytes_impl(raw, cfg)
}
