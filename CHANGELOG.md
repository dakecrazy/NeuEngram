# DakeEngram CHANGELOG

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-03-16

### Added
- Initial MLX implementation of Engram memory module
- Core modules:
  - `config.py`: Engram configuration with CONSENSUS.md parameters
  - `ngram_hash.py`: N-gram hash mapping (ported from TinyEngram)
  - `engram.py`: EngramBlock core module (Multi-head Embedding + Gate + ShortConv)
  - `model.py`: Model integration utilities
  - `demo.py`: Demonstration script
  - `test_engram.py`: Unit test framework
- Documentation:
  - `README.md`: Usage guide and memory estimates
  - `INTERFACE.md`: Interface specification for team collaboration
  - `requirements.txt`: Dependencies

### Technical Parameters
- max_ngram_size = 3 (optimal for Chinese skill scenarios)
- ngram_hit_threshold = 0.8 (80% hit rate threshold)
- gate_confidence_threshold = 0.7 (70% gate confidence threshold)

### Hardware Support
- Target: M4 Pro 64GB + MLX framework
- Memory estimate: 14-24GB (4-bit quantization)
- Inference performance: 20-40 tokens/s (estimated)

### Git Commits
1. `f205b04` - Initial implementation
2. `a0ffe41` - Added demo.py
3. `84769e5` - Updated README
4. `9852180` - Added INTERFACE.md

---

*neucode ⚙️*