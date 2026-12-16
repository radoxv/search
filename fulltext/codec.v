module fulltext

import base.context as bctx
import base.errors
import codec
import codec.text as ctext
import collections.bitset
import storage
import storage.pages

const sfts_v1_header_bytes = 43
const sfts_v2_header_bytes = 76

// SftsMetadata describes the CRC32C-verified header of an encoded SFTS v1 or v2 snapshot.
// SFTS snapshots persist analyzed terms, postings, and tags only — never raw source documents.
pub struct SftsMetadata {
pub:
	format_version       u16
	analyzer_fingerprint u64
	unicode_profile      ctext.UnicodeProfile
	unicode_table_hash   [32]u8
	positions            PositionsPolicy
	revision             u64
	total_tokens         u64
	doc_count            u32
	term_count           u32
	tag_count            u32
}

fn parse_sfts_header(payload []u8) !(SftsMetadata, int) {
	if payload.len < sfts_v1_header_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS header truncated')
	}
	if payload[0] != fulltext_magic[0] || payload[1] != fulltext_magic[1]
		|| payload[2] != fulltext_magic[2] || payload[3] != fulltext_magic[3] {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SFTS magic')
	}
	ver := read_u16_le(payload, 4)
	stored_fp := read_u64_le(payload, 6)
	stored_pos_u8 := payload[14]
	if stored_pos_u8 != u8(PositionsPolicy.term_freq_only)
		&& stored_pos_u8 != u8(PositionsPolicy.with_positions) {
		return errors.new_literal(err_corrupt, .corrupt, 'invalid SFTS positions policy')
	}
	stored_pos := unsafe { PositionsPolicy(stored_pos_u8) }
	if ver == fulltext_format_version {
		u16_hash := ctext.UnicodeProfile.u16_0.table_hash() or {
			errors.destroy_error(err)
			return errors.new_literal(err_corrupt, .corrupt, 'failed to resolve u16_0 table hash')
		}
		rev := read_u64_le(payload, 15)
		total_tokens := read_u64_le(payload, 23)
		doc_count_u32 := read_u32_le(payload, 31)
		term_count_u32 := read_u32_le(payload, 35)
		tag_count_u32 := read_u32_le(payload, 39)
		if rev == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS revision must be >= 1')
		}
		return SftsMetadata{
			format_version:       ver
			analyzer_fingerprint: stored_fp
			unicode_profile:      .u16_0
			unicode_table_hash:   u16_hash
			positions:            stored_pos
			revision:             rev
			total_tokens:         total_tokens
			doc_count:            doc_count_u32
			term_count:           term_count_u32
			tag_count:            tag_count_u32
		}, sfts_v1_header_bytes
	}
	if ver == fulltext_format_version_v2 {
		if payload.len < sfts_v2_header_bytes {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS v2 header truncated')
		}
		prof_u8 := payload[15]
		// SFTS v2 is canonical for post-legacy profiles (.u18_0); .u16_0 canonically uses SFTS v1.
		if prof_u8 != u8(ctext.UnicodeProfile.u18_0) {
			return errors.new_literal(err_corrupt, .corrupt, 'invalid or non-canonical SFTS v2 unicode profile')
		}
		stored_prof := unsafe { ctext.UnicodeProfile(prof_u8) }
		mut stored_hash := [32]u8{}
		for i in 0 .. 32 {
			stored_hash[i] = payload[16 + i]
		}
		rev := read_u64_le(payload, 48)
		total_tokens := read_u64_le(payload, 56)
		doc_count_u32 := read_u32_le(payload, 64)
		term_count_u32 := read_u32_le(payload, 68)
		tag_count_u32 := read_u32_le(payload, 72)
		if rev == 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS revision must be >= 1')
		}
		return SftsMetadata{
			format_version:       ver
			analyzer_fingerprint: stored_fp
			unicode_profile:      stored_prof
			unicode_table_hash:   stored_hash
			positions:            stored_pos
			revision:             rev
			total_tokens:         total_tokens
			doc_count:            doc_count_u32
			term_count:           term_count_u32
			tag_count:            tag_count_u32
		}, sfts_v2_header_bytes
	}
	return errors.new_literal(err_corrupt, .corrupt, 'unsupported SFTS format version')
}

// inspect_sfts_header verifies CRC32C framing and returns the decoded SFTS v1/v2 metadata
// header without allocating or loading postings (useful for pre-open profile inspection).
pub fn inspect_sfts_header(raw []u8) !SftsMetadata {
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS payload too short')
	}
	limits := fulltext_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_codec_err(err) }
	if consumed != raw.len {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS trailing bytes after frame')
	}
	meta, _ := parse_sfts_header(frame.payload)!
	return meta
}

fn hashes_equal_32(a [32]u8, b [32]u8) bool {
	for i in 0 .. 32 {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn fulltext_codec_limits(max_bytes u64) codec.Limits {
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
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext codec size limit exceeded')
	}
	return errors.new_literal(err_corrupt, .corrupt, 'corrupt fulltext binary payload')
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
		return errors.new_literal(err_not_found, .not_found, 'fulltext snapshot key not found in store')
	}
	view := gr.value_view()
	mut out := []u8{len: view.len, cap: view.len}
	for i in 0 .. view.len {
		out[i] = view[i]
	}
	tx.rollback() or { errors.destroy_error(err) }
	return out
}

fn wrap_sfts_frame(payload []u8) ![]u8 {
	total := codec.frame_header_bytes + payload.len + codec.frame_checksum_bytes
	limits := fulltext_codec_limits(u64(total))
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

fn bitmap_add_u32(mut bm bitset.Bitmap, id u32) ! {
	_ = bm.add(id)!
}

fn bitmap_intersect_mut(mut bm bitset.Bitmap, other &bitset.Bitmap) ! {
	next_bm := bm.intersection(other) or { return map_bitset_err(err) }
	bm.destroy()
	bm = next_bm
}

fn bitmap_union_mut(mut bm bitset.Bitmap, other &bitset.Bitmap) ! {
	next_bm := bm.union_with(other) or { return map_bitset_err(err) }
	bm.destroy()
	bm = next_bm
}

fn bitmap_destroy_mut(mut bm bitset.Bitmap) {
	bm.destroy()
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

// encode_bytes serializes idx as a CRC32C-framed SFTS payload (caller owns returned []u8).
pub fn (idx &Index) encode_bytes() ![]u8 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	d := &st.data
	prof := d.az.unicode_profile()
	is_v2 := prof != .u16_0
	header_len := if is_v2 { sfts_v2_header_bytes } else { sfts_v1_header_bytes }
	mut exact_len := header_len + d.live_doc_count * 8
	for term in d.terms {
		if !term.live {
			continue
		}
		exact_len += 8 + term.text.len
		for p in term.postings {
			exact_len += 8
			if d.positions == .with_positions {
				exact_len += 4 + p.positions.len * 4
			}
		}
	}
	for tag in d.tags {
		if !tag.live {
			continue
		}
		exact_len += 8 + tag.text.len + int(tag.doc_bitmap.cardinality()) * 4
	}
	mut payload := []u8{len: exact_len, cap: exact_len}
	payload[0] = fulltext_magic[0]
	payload[1] = fulltext_magic[1]
	payload[2] = fulltext_magic[2]
	payload[3] = fulltext_magic[3]
	mut pos := 0
	if is_v2 {
		tbl_hash := d.az.unicode_table_hash() or {
			unsafe { payload.free() }
			return map_analyzer_err(err)
		}
		put_u16_le(mut payload, 4, fulltext_format_version_v2)
		put_u64_le(mut payload, 6, d.az.fingerprint())
		payload[14] = u8(d.positions)
		payload[15] = u8(prof)
		for i in 0 .. 32 {
			payload[16 + i] = tbl_hash[i]
		}
		put_u64_le(mut payload, 48, st.rev)
		put_u64_le(mut payload, 56, d.total_tokens)
		put_u32_le(mut payload, 64, u32(d.live_doc_count))
		put_u32_le(mut payload, 68, u32(d.live_term_count))
		put_u32_le(mut payload, 72, u32(d.live_tag_count))
		pos = sfts_v2_header_bytes
	} else {
		put_u16_le(mut payload, 4, fulltext_format_version)
		put_u64_le(mut payload, 6, d.az.fingerprint())
		payload[14] = u8(d.positions)
		put_u64_le(mut payload, 15, st.rev)
		put_u64_le(mut payload, 23, d.total_tokens)
		put_u32_le(mut payload, 31, u32(d.live_doc_count))
		put_u32_le(mut payload, 35, u32(d.live_term_count))
		put_u32_le(mut payload, 39, u32(d.live_tag_count))
		pos = sfts_v1_header_bytes
	}
	for doc in d.docs {
		if !doc.live {
			continue
		}
		put_u32_le(mut payload, pos, u32(doc.id))
		put_u32_le(mut payload, pos + 4, u32(doc.doc_len))
		pos += 8
	}
	for term in d.terms {
		if !term.live {
			continue
		}
		put_u32_le(mut payload, pos, u32(term.text.len))
		pos += 4
		for i in 0 .. term.text.len {
			payload[pos + i] = term.text[i]
		}
		pos += term.text.len
		put_u32_le(mut payload, pos, u32(term.postings.len))
		pos += 4
		for p in term.postings {
			put_u32_le(mut payload, pos, u32(p.doc_id))
			put_u32_le(mut payload, pos + 4, u32(p.tf))
			pos += 8
			if d.positions == .with_positions {
				put_u32_le(mut payload, pos, u32(p.positions.len))
				pos += 4
				for pv in p.positions {
					put_u32_le(mut payload, pos, u32(pv))
					pos += 4
				}
			}
		}
	}
	for ti in 0 .. d.tags.len {
		if !d.tags[ti].live {
			continue
		}
		put_u32_le(mut payload, pos, u32(d.tags[ti].text.len))
		pos += 4
		for i in 0 .. d.tags[ti].text.len {
			payload[pos + i] = d.tags[ti].text[i]
		}
		pos += d.tags[ti].text.len
		cnt := u32(d.tags[ti].doc_bitmap.cardinality())
		put_u32_le(mut payload, pos, cnt)
		pos += 4
		mut it := d.tags[ti].doc_bitmap.iter()
		for {
			did := it.next() or { break }
			put_u32_le(mut payload, pos, did)
			pos += 4
		}
	}
	res := wrap_sfts_frame(payload) or {
		unsafe { payload.free() }
		return err
	}
	unsafe { payload.free() }
	return res
}

// decode_bytes_with_profile validates SFTS v1/v2 framing, CRC32C checksum, UnicodeProfile,
// UCD table_hash, PositionsPolicy, and analyzer fingerprint parity against (cfg, profile).
// Legacy SFTS v1 payloads are accepted strictly under .u16_0 and fail closed with
// err_analyzer_mismatch (110211) under any other profile.
pub fn decode_bytes_with_profile(raw []u8, cfg IndexConfig, profile ctext.UnicodeProfile) !Index {
	cfg.validate()!
	validate_fulltext_profile(profile)!
	if raw.len < codec.frame_header_bytes + codec.frame_checksum_bytes {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS payload too short')
	}
	limits := fulltext_codec_limits(u64(raw.len))
	frame, consumed := codec.decode_frame(raw, .crc32c, limits) or { return map_codec_err(err) }
	if consumed != raw.len {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS trailing bytes after frame')
	}
	payload := frame.payload
	meta, header_len := parse_sfts_header(payload)!
	expected_fp := cfg.analyzer.fingerprint_for(profile) or { return map_analyzer_err(err) }
	expected_hash := profile.table_hash() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid unicode profile')
	}
	if meta.unicode_profile != profile || !hashes_equal_32(meta.unicode_table_hash, expected_hash)
		|| meta.analyzer_fingerprint != expected_fp || meta.positions != cfg.positions {
		return errors.new_literal(err_analyzer_mismatch, .conflict, 'SFTS analyzer profile, table hash, fingerprint, or positions policy mismatch')
	}
	rev := meta.revision
	total_tokens := meta.total_tokens
	doc_count_u32 := meta.doc_count
	term_count_u32 := meta.term_count
	tag_count_u32 := meta.tag_count
	if u64(doc_count_u32) > u64(cfg.max_docs) || u64(term_count_u32) > u64(cfg.max_terms)
		|| u64(tag_count_u32) > u64(cfg.max_tags) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SFTS counts exceed configured IndexConfig bounds')
	}
	doc_count := int(doc_count_u32)
	term_count := int(term_count_u32)
	tag_count := int(tag_count_u32)
	min_payload := u64(header_len) + u64(doc_count) * 8 + u64(term_count) * 17 + u64(tag_count) * 13
	if min_payload > u64(payload.len) {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS counts exceed payload length')
	}
	min_budget := u64(doc_count) * 64 + u64(term_count) + u64(tag_count)
	if min_budget > cfg.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SFTS exceeds memory_budget_bytes')
	}

	mut st := new_fulltext_state_with_profile(cfg, profile)!
	mut ok := false
	defer {
		if !ok {
			free_fulltext_state(mut st)
		}
	}
	st.rev = rev
	st.data.total_tokens = total_tokens

	mut doc_tf_sums := []u64{}
	mut doc_pos_counts := []u64{}
	if doc_count > 0 {
		doc_tf_sums = []u64{len: doc_count, cap: doc_count}
		doc_pos_counts = []u64{len: doc_count, cap: doc_count}
	}
	defer {
		unsafe {
			if doc_tf_sums.cap > 0 {
				doc_tf_sums.free()
			}
			if doc_pos_counts.cap > 0 {
				doc_pos_counts.free()
			}
		}
	}

	mut pos := header_len
	mut sum_doc_len := u64(0)
	if doc_count > 0 {
		st.data.docs = []DocEntry{cap: doc_count}
		unsafe {
			st.data.docs.flags.set(.noslices)
		}
	}
	for _ in 0 .. doc_count {
		if payload.len - pos < 8 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS document table truncated')
		}
		did := DocId(read_u32_le(payload, pos))
		dl := int(read_u32_le(payload, pos + 4))
		pos += 8
		if did == 0 || dl < 0 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid doc_id or doc_len')
		}
		if st.data.doc_map.contains(u64(did)) {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS duplicate doc_id')
		}
		sum_doc_len += u64(dl)
		slot := st.data.docs.len
		st.data.docs << DocEntry{
			id:       did
			live:     true
			doc_len:  dl
			term_ids: []int{}
			tag_ids:  []int{}
		}
		st.data.doc_map.set(u64(did), slot)!
		bitmap_add_tracked(mut st.data.live_docs, mut st.data.live_doc_keys, u32(did))!
		st.data.live_doc_count++
	}
	if sum_doc_len != total_tokens {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS total_tokens mismatch')
	}

	if term_count > 0 {
		st.data.terms = []TermEntry{cap: term_count}
		unsafe {
			st.data.terms.flags.set(.noslices)
		}
	}
	per_posting_min := if cfg.positions == .with_positions { u64(16) } else { u64(8) }
	for _ in 0 .. term_count {
		if payload.len - pos < 4 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS term length truncated')
		}
		tlen := int(read_u32_le(payload, pos))
		pos += 4
		if tlen <= 0 || u64(payload.len - pos) < u64(tlen) + u64(4) {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS term bytes truncated or empty')
		}
		mut tbytes := []u8{len: tlen, cap: tlen}
		for i in 0 .. tlen {
			tbytes[i] = payload[pos + i]
		}
		pos += tlen
		validate_utf8_bytes(tbytes) or {
			errors.destroy_error(err)
			unsafe { tbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS term is not valid UTF-8')
		}
		if st.data.find_term_index_bytes(tbytes) >= 0 {
			unsafe { tbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS duplicate term entry')
		}
		pcnt := int(read_u32_le(payload, pos))
		pos += 4
		if pcnt <= 0 || pcnt > doc_count || u64(pcnt) * per_posting_min > u64(payload.len - pos) {
			unsafe { tbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid posting count')
		}
		if u64(pcnt) * u64(24) > cfg.memory_budget_bytes {
			unsafe { tbytes.free() }
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SFTS exceeds memory_budget_bytes')
		}
		t_slot := st.data.terms.len
		h := st.data.hb.hash_bytes(tbytes)
		old_head := st.data.term_buckets.get(h) or { -1 }
		tbm := bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: cfg.max_containers
		}) or {
			unsafe { tbytes.free() }
			return map_bitset_err(err)
		}
		st.data.terms << TermEntry{
			text:           tbytes
			hash:           h
			next_bucket:    old_head
			live:           true
			doc_bitmap:     tbm
			container_keys: []u16{}
			postings:       []PostingEntry{cap: pcnt}
			blocks:         []PostingBlock{cap: (pcnt + bmw_block_size - 1) / bmw_block_size}
		}
		unsafe {
			st.data.terms[t_slot].postings.flags.set(.noslices)
			st.data.terms[t_slot].blocks.flags.set(.noslices)
		}
		st.data.term_buckets.set(h, t_slot)!
		st.data.live_term_count++
		for _ in 0 .. pcnt {
			if payload.len - pos < 8 {
				return errors.new_literal(err_corrupt, .corrupt, 'SFTS posting header truncated')
			}
			did := DocId(read_u32_le(payload, pos))
			tf := int(read_u32_le(payload, pos + 4))
			pos += 8
			if did == 0 || tf <= 0 || !st.data.doc_map.contains(u64(did))
				|| st.data.terms[t_slot].doc_bitmap.contains(u32(did)) {
				return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid or duplicate posting doc_id/tf')
			}
			mut positions := []int{}
			if cfg.positions == .with_positions {
				if payload.len - pos < 4 {
					return errors.new_literal(err_corrupt, .corrupt, 'SFTS position count truncated')
				}
				pos_cnt := int(read_u32_le(payload, pos))
				pos += 4
				if pos_cnt != tf || u64(pos_cnt) * 4 > u64(payload.len - pos) {
					return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid position count or truncated positions')
				}
				if u64(pos_cnt) * 8 > cfg.memory_budget_bytes {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'SFTS exceeds memory_budget_bytes')
				}
				positions = []int{cap: pos_cnt}
				unsafe {
					positions.flags.set(.noslices)
				}
				mut prev_p := 0
				for _ in 0 .. pos_cnt {
					pv := int(read_u32_le(payload, pos))
					pos += 4
					if pv <= prev_p {
						unsafe { positions.free() }
						return errors.new_literal(err_corrupt, .corrupt, 'SFTS positions must be positive and strictly increasing')
					}
					prev_p = pv
					positions << pv
				}
			}
			bitmap_add_tracked(mut st.data.terms[t_slot].doc_bitmap, mut st.data.terms[t_slot].container_keys,
				u32(did)) or {
				if positions.cap > 0 {
					unsafe { positions.free() }
				}
				return err
			}
			d_slot := st.data.doc_map.get(u64(did)) or { continue }
			insert_posting_sorted(mut st.data.terms[t_slot].postings, mut st.data.terms[t_slot].blocks,
				PostingEntry{
					doc_id:    did
					tf:        tf
					doc_len:   st.data.docs[d_slot].doc_len
					positions: positions
				})
			doc_tf_sums[d_slot] += u64(tf)
			doc_pos_counts[d_slot] += u64(positions.len)
			unsafe {
				st.data.docs[d_slot].term_ids.flags.set(.noslices)
			}
			st.data.docs[d_slot].term_ids << t_slot
		}
	}

	for i in 0 .. doc_count {
		if doc_tf_sums[i] != u64(st.data.docs[i].doc_len) {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS document sum(tf) != doc_len')
		}
	}

	if tag_count > 0 {
		st.data.tags = []TagEntry{cap: tag_count}
		unsafe {
			st.data.tags.flags.set(.noslices)
		}
	}
	for _ in 0 .. tag_count {
		if payload.len - pos < 4 {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS tag length truncated')
		}
		tglen := int(read_u32_le(payload, pos))
		pos += 4
		if tglen <= 0 || u64(payload.len - pos) < u64(tglen) + u64(4) {
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS tag bytes truncated or empty')
		}
		mut tgbytes := []u8{len: tglen, cap: tglen}
		for i in 0 .. tglen {
			tgbytes[i] = payload[pos + i]
		}
		pos += tglen
		validate_utf8_bytes(tgbytes) or {
			errors.destroy_error(err)
			unsafe { tgbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS tag is not valid UTF-8')
		}
		if st.data.find_tag_index_bytes(tgbytes) >= 0 {
			unsafe { tgbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS duplicate tag entry')
		}
		dcnt := int(read_u32_le(payload, pos))
		pos += 4
		if dcnt <= 0 || dcnt > doc_count || u64(dcnt) * 4 > u64(payload.len - pos) {
			unsafe { tgbytes.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid tag doc count')
		}
		tg_slot := st.data.tags.len
		h := st.data.hb.hash_bytes(tgbytes)
		old_head := st.data.tag_buckets.get(h) or { -1 }
		tgbm := bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: cfg.max_containers
		}) or {
			unsafe { tgbytes.free() }
			return map_bitset_err(err)
		}
		st.data.tags << TagEntry{
			text:           tgbytes
			hash:           h
			next_bucket:    old_head
			live:           true
			doc_bitmap:     tgbm
			container_keys: []u16{}
		}
		st.data.tag_buckets.set(h, tg_slot)!
		st.data.live_tag_count++
		for _ in 0 .. dcnt {
			did := DocId(read_u32_le(payload, pos))
			pos += 4
			if did == 0 || !st.data.doc_map.contains(u64(did))
				|| st.data.tags[tg_slot].doc_bitmap.contains(u32(did)) {
				return errors.new_literal(err_corrupt, .corrupt, 'SFTS invalid or duplicate tag doc_id')
			}
			bitmap_add_tracked(mut st.data.tags[tg_slot].doc_bitmap, mut st.data.tags[tg_slot].container_keys,
				u32(did))!
			d_slot := st.data.doc_map.get(u64(did)) or { continue }
			unsafe {
				st.data.docs[d_slot].tag_ids.flags.set(.noslices)
			}
			st.data.docs[d_slot].tag_ids << tg_slot
		}
	}

	if pos != payload.len {
		return errors.new_literal(err_corrupt, .corrupt, 'SFTS trailing bytes in payload')
	}

	// Charge exact retained footprint (docs + decoded positions + term/tag UTF-8 bytes) in one aggregate lease.
	mut total_bytes := u64(0)
	for i in 0 .. st.data.docs.len {
		if !st.data.docs[i].live {
			continue
		}
		total_bytes += doc_footprint_bytes(st.data.docs[i].term_ids.len, int(doc_pos_counts[i]),
			st.data.docs[i].tag_ids.len)
	}
	for t in st.data.terms {
		if t.live {
			total_bytes += u64(t.text.len)
		}
	}
	for tg in st.data.tags {
		if tg.live {
			total_bytes += u64(tg.text.len)
		}
	}
	sync_active_lease_locked(mut st.data, total_bytes)!

	ok = true
	return Index{
		state:       st
		initialized: true
	}
}

// decode_bytes validates SFTS framing, checksum, and analyzer fingerprint parity against cfg
// under the frozen legacy .u16_0 Unicode profile.
pub fn decode_bytes(raw []u8, cfg IndexConfig) !Index {
	return decode_bytes_with_profile(raw, cfg, .u16_0)
}

// save_to_store persists idx into st under key at durability, returning commit_ts.
pub fn (idx &Index) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'index is uninitialized')
	}
	data := idx.encode_bytes()!
	defer {
		unsafe { data.free() }
	}
	return write_store_bytes(ctx, mut st, key, data, durability)
}

// load_from_store_with_profile loads and validates an SFTS v1/v2 snapshot from st under key
// against (cfg, profile). Fails closed on .unset profile or profile/fingerprint mismatch.
pub fn load_from_store_with_profile(ctx &bctx.Context, mut st storage.Store, key []u8, cfg IndexConfig, profile ctext.UnicodeProfile) !Index {
	cfg.validate()!
	validate_fulltext_profile(profile)!
	raw := read_store_bytes(ctx, mut st, key)!
	defer {
		unsafe { raw.free() }
	}
	return decode_bytes_with_profile(raw, cfg, profile)
}

// load_from_store loads and validates an SFTS snapshot from st under key against cfg
// under the frozen legacy .u16_0 Unicode profile.
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg IndexConfig) !Index {
	return load_from_store_with_profile(ctx, mut st, key, cfg, .u16_0)
}
