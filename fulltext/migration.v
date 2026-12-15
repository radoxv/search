// Shadow-index migration contract and consumer-coordinated rebuild state machine.
// Honest scope boundary: SFTS snapshots store analyzed terms, posting lists, and tags
// ONLY — never raw source documents. Rebuilding an index from one UnicodeProfile or
// AnalyzerConfig to another therefore requires a consumer-owned authoritative raw-document
// source, a durable mutation/deletion journal with monotonic sequence numbers, a snapshot
// watermark, bounded catch-up, dual-index storage quota verification, and a writer-quiesced
// atomic generation switch.
module fulltext

import base.errors
import codec
import codec.text as ctext
import search.analyzer

// MigrationPhase identifies the explicit lifecycle stage of a shadow-index rebuild.
// Zero value .unset fails closed.
pub enum MigrationPhase {
	unset
	planned
	backfilling
	catching_up
	switched
	aborted
}

// JournalOpKind identifies a consumer mutation journal entry replayed during catch-up.
// Zero value .unset fails closed.
pub enum JournalOpKind {
	unset
	upsert
	remove
}

// JournalEntry represents one durable mutation or deletion recorded by the consumer's
// authoritative write log after watermark_seq.
pub struct JournalEntry {
pub:
	seq u64
	op  JournalOpKind
	doc Document
}

// validate checks that seq >= 1, op is explicit, and doc.id is valid.
pub fn (e JournalEntry) validate() ! {
	if e.seq == 0 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'journal entry seq must be >= 1')
	}
	if e.op == .unset {
		return errors.new_literal(err_invalid_query, .invalid_input, 'journal entry op must not be unset')
	}
	if e.doc.id == 0 {
		return errors.new_literal(err_invalid_doc_id, .invalid_input, 'journal entry doc.id must be non-zero')
	}
}

// ShadowMigrationConfig declares the explicit source/target analyzer profiles, consumer
// watermark, catch-up bound, and dual-index storage quota for a shadow rebuild.
// Zero value fails closed on validate().
pub struct ShadowMigrationConfig {
pub:
	source_analyzer         analyzer.AnalyzerConfig
	source_profile          ctext.UnicodeProfile
	target_config           IndexConfig
	target_profile          ctext.UnicodeProfile
	watermark_seq           u64
	max_catchup_entries     int
	source_index_bytes      u64
	available_storage_bytes u64
}

fn required_dual_storage_bytes(source_index_bytes u64, target_budget_bytes u64) !u64 {
	// Conservative dual-index residency requirement: live source stays untouched while
	// shadow index builds up to target_budget_bytes (or at least source_index_bytes),
	// plus SFTS v2 framing + header + CRC32C overhead.
	frame_overhead := u64(codec.frame_header_bytes + sfts_v2_header_bytes + codec.frame_checksum_bytes)
	base_shadow := if target_budget_bytes > source_index_bytes {
		target_budget_bytes
	} else {
		source_index_bytes
	}
	if base_shadow > max_u64 - frame_overhead {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'dual-index storage estimate overflow')
	}
	shadow_need := base_shadow + frame_overhead
	if source_index_bytes > max_u64 - shadow_need {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'dual-index storage estimate overflow')
	}
	return source_index_bytes + shadow_need
}

// validate verifies source/target configs and profiles, distinct semantic identity,
// positive watermark/catch-up bounds, and sufficient dual-index storage quota.
pub fn (c ShadowMigrationConfig) validate() ! {
	c.source_analyzer.validate() or { return map_analyzer_err(err) }
	validate_fulltext_profile(c.source_profile)!
	c.target_config.validate()!
	validate_fulltext_profile(c.target_profile)!
	if c.watermark_seq == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'shadow migration watermark_seq must be >= 1')
	}
	if c.max_catchup_entries < 1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'shadow migration max_catchup_entries must be >= 1')
	}
	src_fp := c.source_analyzer.fingerprint_for(c.source_profile) or {
		return map_analyzer_err(err)
	}
	dst_fp := c.target_config.analyzer.fingerprint_for(c.target_profile) or {
		return map_analyzer_err(err)
	}
	if c.source_profile == c.target_profile && src_fp == dst_fp {
		return errors.new_literal(err_invalid_config, .invalid_input, 'source and target analyzer profile/fingerprint are identical')
	}
	req_bytes := required_dual_storage_bytes(c.source_index_bytes, c.target_config.memory_budget_bytes)!
	if c.available_storage_bytes < req_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'available_storage_bytes insufficient for dual-index shadow migration')
	}
}

// ShadowMigrationPlan is the immutable preflight contract describing a profile/analyzer
// migration. It explicitly surfaces that SFTS does NOT contain raw documents and that
// cross-profile rebuild requires consumer-owned raw document + mutation journal sources.
pub struct ShadowMigrationPlan {
pub:
	source_profile               ctext.UnicodeProfile
	target_profile               ctext.UnicodeProfile
	source_fingerprint           u64
	target_fingerprint           u64
	source_table_hash            [32]u8
	target_table_hash            [32]u8
	sfts_contains_raw_documents  bool
	requires_raw_document_source bool
	requires_mutation_journal    bool
	watermark_seq                u64
	max_catchup_entries          int
	required_dual_storage_bytes  u64
}

// plan_shadow_migration validates cfg and produces an immutable ShadowMigrationPlan
// without allocating an index or mutating any storage.
pub fn plan_shadow_migration(cfg ShadowMigrationConfig) !ShadowMigrationPlan {
	cfg.validate()!
	src_fp := cfg.source_analyzer.fingerprint_for(cfg.source_profile) or {
		return map_analyzer_err(err)
	}
	dst_fp := cfg.target_config.analyzer.fingerprint_for(cfg.target_profile) or {
		return map_analyzer_err(err)
	}
	src_hash := cfg.source_profile.table_hash() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid source unicode profile')
	}
	dst_hash := cfg.target_profile.table_hash() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid target unicode profile')
	}
	req_bytes := required_dual_storage_bytes(cfg.source_index_bytes, cfg.target_config.memory_budget_bytes)!
	return ShadowMigrationPlan{
		source_profile:               cfg.source_profile
		target_profile:               cfg.target_profile
		source_fingerprint:           src_fp
		target_fingerprint:           dst_fp
		source_table_hash:            src_hash
		target_table_hash:            dst_hash
		sfts_contains_raw_documents:  false
		requires_raw_document_source: true
		requires_mutation_journal:    true
		watermark_seq:                cfg.watermark_seq
		max_catchup_entries:          cfg.max_catchup_entries
		required_dual_storage_bytes:  req_bytes
	}
}

// ShadowBuilder orchestrates an in-memory, abortable, consumer-driven shadow-index rebuild
// (on abort or process crash, the live source index remains untouched and rebuild restarts
// cleanly from the consumer's raw-document source and durable journal):
// 1. Consumer snapshots its authoritative raw-document store at watermark_seq and feeds
//    documents via backfill_doc() while the live source index remains untouched.
// 2. Consumer calls begin_catchup() and replays its complete, gap-free durable journal
//    for seq > watermark_seq via apply_journal_entry() (strictly monotonic, bounded by
//    max_catchup_entries). Journal completeness between watermark_seq and writer_quiesced_seq
//    is a consumer-owned prerequisite.
// 3. Consumer quiesces writes at writer_quiesced_seq and calls finalize_for_switch(writer_quiesced_seq),
//    which fails closed unless writer_quiesced_seq == applied_seq so catch-up reaches the
//    writer's quiesce watermark before atomic cutover.
// Call destroy() idempotently under -gc none (no-op after finalize_for_switch transfer).
pub struct ShadowBuilder {
mut:
	target                      Index
	owns_target                 bool
	stage                       MigrationPhase
	source_profile              ctext.UnicodeProfile
	target_profile              ctext.UnicodeProfile
	source_fingerprint          u64
	target_fingerprint          u64
	watermark                   u64
	applied                     u64
	catchup_count               int
	max_catchup                 int
	required_dual_storage_bytes u64
	backfilled_docs             int
	initialized                 bool
}

// new_shadow_builder validates cfg (including dual-index storage quota), constructs the
// isolated target Index under cfg.target_profile, and enters MigrationPhase.backfilling.
pub fn new_shadow_builder(cfg ShadowMigrationConfig) !ShadowBuilder {
	plan := plan_shadow_migration(cfg)!
	target := new_index_with_profile(cfg.target_config, cfg.target_profile)!
	return ShadowBuilder{
		target:                      target
		owns_target:                 true
		stage:                       .backfilling
		source_profile:              plan.source_profile
		target_profile:              plan.target_profile
		source_fingerprint:          plan.source_fingerprint
		target_fingerprint:          plan.target_fingerprint
		watermark:                   plan.watermark_seq
		applied:                     plan.watermark_seq
		catchup_count:               0
		max_catchup:                 plan.max_catchup_entries
		required_dual_storage_bytes: plan.required_dual_storage_bytes
		backfilled_docs:             0
		initialized:                 true
	}
}

// is_valid reports whether sb is initialized and has not been destroyed.
pub fn (sb &ShadowBuilder) is_valid() bool {
	return sb.initialized
}

// phase returns the current MigrationPhase (.unset if uninitialized).
pub fn (sb &ShadowBuilder) phase() MigrationPhase {
	if !sb.initialized {
		return .unset
	}
	return sb.stage
}

// watermark_seq returns the consumer backfill snapshot watermark (0 if uninitialized).
pub fn (sb &ShadowBuilder) watermark_seq() u64 {
	if !sb.initialized {
		return 0
	}
	return sb.watermark
}

// applied_seq returns the highest journal sequence reflected in the shadow index.
pub fn (sb &ShadowBuilder) applied_seq() u64 {
	if !sb.initialized {
		return 0
	}
	return sb.applied
}

// backfilled_count returns how many raw documents were added during backfill.
pub fn (sb &ShadowBuilder) backfilled_count() int {
	if !sb.initialized {
		return 0
	}
	return sb.backfilled_docs
}

// catchup_applied returns how many post-watermark journal entries were replayed.
pub fn (sb &ShadowBuilder) catchup_applied() int {
	if !sb.initialized {
		return 0
	}
	return sb.catchup_count
}

// plan returns the ShadowMigrationPlan associated with this builder.
pub fn (sb &ShadowBuilder) plan() !ShadowMigrationPlan {
	if !sb.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'shadow builder is uninitialized')
	}
	src_hash := sb.source_profile.table_hash() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid source unicode profile')
	}
	dst_hash := sb.target_profile.table_hash() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid target unicode profile')
	}
	return ShadowMigrationPlan{
		source_profile:               sb.source_profile
		target_profile:               sb.target_profile
		source_fingerprint:           sb.source_fingerprint
		target_fingerprint:           sb.target_fingerprint
		source_table_hash:            src_hash
		target_table_hash:            dst_hash
		sfts_contains_raw_documents:  false
		requires_raw_document_source: true
		requires_mutation_journal:    true
		watermark_seq:                sb.watermark
		max_catchup_entries:          sb.max_catchup
		required_dual_storage_bytes:  sb.required_dual_storage_bytes
	}
}

// backfill_doc indexes one raw document from the consumer's watermark snapshot.
// Fails closed unless phase() == .backfilling.
pub fn (mut sb ShadowBuilder) backfill_doc(doc Document) ! {
	if !sb.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'shadow builder is uninitialized')
	}
	if sb.stage != .backfilling || !sb.owns_target {
		return errors.new_literal(err_migration_conflict, .conflict, 'backfill_doc requires backfilling phase')
	}
	sb.target.add(doc)!
	sb.backfilled_docs++
}

// begin_catchup seals backfill and transitions to MigrationPhase.catching_up.
pub fn (mut sb ShadowBuilder) begin_catchup() ! {
	if !sb.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'shadow builder is uninitialized')
	}
	if sb.stage != .backfilling || !sb.owns_target {
		return errors.new_literal(err_migration_conflict, .conflict, 'begin_catchup requires backfilling phase')
	}
	sb.stage = .catching_up
}

// apply_journal_entry replays one consumer mutation/deletion journal entry during catch-up.
// Entries with seq <= watermark_seq are ignored as already covered by the backfill snapshot;
// entries with seq > watermark_seq must be strictly monotonic (seq > applied_seq) and within
// max_catchup_entries. Fails atomically on validation, ordering, or budget errors.
pub fn (mut sb ShadowBuilder) apply_journal_entry(entry JournalEntry) ! {
	if !sb.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'shadow builder is uninitialized')
	}
	if sb.stage != .catching_up || !sb.owns_target {
		return errors.new_literal(err_migration_conflict, .conflict, 'apply_journal_entry requires catching_up phase')
	}
	entry.validate()!
	if entry.seq <= sb.watermark {
		return
	}
	if entry.seq <= sb.applied {
		return errors.new_literal(err_migration_conflict, .conflict, 'journal sequence must be strictly monotonic above applied_seq')
	}
	if sb.catchup_count >= sb.max_catchup {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'shadow migration max_catchup_entries exceeded')
	}
	match entry.op {
		.upsert {
			sb.target.upsert(entry.doc)!
		}
		.remove {
			_ = sb.target.remove(entry.doc.id)!
		}
		.unset {
			return errors.new_literal(err_invalid_query, .invalid_input, 'journal entry op must not be unset')
		}
	}
	sb.applied = entry.seq
	sb.catchup_count++
}

// finalize_for_switch verifies writer_quiesced_seq == applied_seq (confirming catch-up reached
// the consumer's quiesce watermark; journal completeness remains a consumer prerequisite) and
// transfers ownership of the built target Index to the caller. On mismatch, fails closed with
// err_migration_conflict keeping sb reusable for additional catch-up entries.
pub fn (mut sb ShadowBuilder) finalize_for_switch(writer_quiesced_seq u64) !Index {
	if !sb.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'shadow builder is uninitialized')
	}
	if sb.stage != .catching_up || !sb.owns_target {
		return errors.new_literal(err_migration_conflict, .conflict, 'finalize_for_switch requires catching_up phase')
	}
	if writer_quiesced_seq != sb.applied {
		return errors.new_literal(err_migration_conflict, .conflict, 'writer_quiesced_seq does not match shadow applied_seq')
	}
	out := sb.target
	sb.target = Index{}
	sb.owns_target = false
	sb.stage = .switched
	return out
}

// abort discards the shadow index and transitions to MigrationPhase.aborted without touching
// the caller's live source index. Idempotent.
pub fn (mut sb ShadowBuilder) abort() {
	if !sb.initialized {
		return
	}
	if sb.owns_target {
		sb.target.destroy()
		sb.owns_target = false
	}
	if sb.stage != .switched {
		sb.stage = .aborted
	}
}

// destroy releases any un-transferred shadow index resources. Strictly idempotent under -gc none.
pub fn (mut sb ShadowBuilder) destroy() {
	if !sb.initialized {
		return
	}
	if sb.owns_target {
		sb.target.destroy()
		sb.owns_target = false
	}
	sb.stage = .unset
	sb.source_profile = .unset
	sb.target_profile = .unset
	sb.source_fingerprint = 0
	sb.target_fingerprint = 0
	sb.watermark = 0
	sb.applied = 0
	sb.catchup_count = 0
	sb.max_catchup = 0
	sb.required_dual_storage_bytes = 0
	sb.backfilled_docs = 0
	sb.initialized = false
}
