Module {
	name: 'search'
	description: 'Explicit-policy full-text and vector retrieval library for V: versioned Unicode 16.0.0 text analyzer, inverted index with Roaring bitmap postings, boolean/phrase queries, and BM25 ranking; exact and HNSW nearest-neighbor vector search with explicit metrics, zero-norm handling, bitmap filters, and tombstone compaction; Product Quantization (PQ/ADC); and hybrid RRF/weighted fusion with storage-backed snapshots'
	version: '0.1.0'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/search'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/codec',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/tasks',
		'https://github.com/radoxv/storage',
	]
}
