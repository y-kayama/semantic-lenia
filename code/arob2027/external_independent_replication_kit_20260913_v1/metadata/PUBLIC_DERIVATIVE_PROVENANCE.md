# Public Derivative Provenance Record (`external_independent_replication_kit_20260913_v1`)

This directory is a **sanitized public derivative** prepared for the public GitHub Ver. 3.0 (`v3.0`) release. Prof. Kojiro Hata's SHA-256 sealed original archive is preserved immutably offline and is never altered.

## Provenance Metadata

- **Source Package Identifier:** `SemanticLenia_AA4_AA12-AA15_20261123_185310.zip :: evidence/semantic_lenia_8b_research/external_independent_replication_kit_20260913_v1`
- **Source Archive SHA-256:** `aaedf8835828b59e48c31547467f84c97bcb4c7d15319cc590474831cae58a51`
- **Source Top-Level Manifest SHA-256 (`PACKAGE_MANIFEST.json`):** `7219a290e4ad90fe53fef3be2053ff2392eb143085653de6c8b6c3b6a401b0dd`
- **Source Kit Manifest SHA-256 (`PACKAGE_SHA256_MANIFEST.csv`):** `24bb9e6df629a96c5d73f0865d0b642375e885bafb0e33c1fafe4de3bb3d5bf9`
- **Source Primary Inputs Manifest SHA-256 (`PRIMARY_INPUTS_SHA256_MANIFEST.csv`):** `19ad709e6093ced74150e7b3153b34f0e2ac2ebe31f894902abb3a9364985a2a`
- **Transformation Type:** excluded non-portable `.pyc` manifest entry; sanitized local absolute paths (`<HATA_LOCAL_ROOT>/`, `<LOCAL_WORKSPACE>/`) and internal filename placeholders (`<INTERNAL_AUDIT_MEMO_20260912.md>`, `<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>`); updated `README_FIRST_JA.md` checksum reference to `PUBLIC_RELEASE_SHA256_MANIFEST.csv`; regenerated public-derivative manifests from real public files only
- **Public Derivative Generation Date:** `2026-12-06`
- **Public Derivative Manifest (`metadata/PUBLIC_RELEASE_SHA256_MANIFEST.csv`, 29 files) SHA-256:** `4d7a11e460d4a27688bbc2495d4df1f153419c0c2fd32424a42d15ff68613fc2`
- **Public Derivative Primary Inputs Manifest SHA-256:** `ccf06b891e9211d39c54d7129175d1aac70042b37aa76d800e39e77c11026bab`

## Excluded Non-Portable Bytecode Entry

- `verifier/__pycache__/decimal_cleanroom_core.cpython-312.pyc` (`42,879` bytes, SHA-256 `804dec0e867379c0d1e4c22fae6141704fbec1f929913143b93bdda16e015126`)

## Original vs. Public Derivative Digests (Sanitized & Regenerated Files)

| Relative Path | Transformation | Original SHA-256 | Public Derivative SHA-256 | Numeric Payload Identical |
| :--- | :--- | :--- | :--- | :---: |
| `primary_inputs/aa10_candidate_result.json` | sanitized local absolute paths | `f4fa5fd4d077197ba458696684039928f9527219b7f3cd5cfc659bf193970fbc` | `34750f80e12985d6c8c01e6e7a6476ac4ce851822fef59f044f04e8ef3d767bc` | Yes |
| `primary_inputs/aa2_fixed_context_run_lock.json` | sanitized local absolute paths and redacted internal audit/draft filenames | `857626f003c5c36269b68f74aad5b98dc643b44388dc38c58dc9f8610c2f4739` | `46594a586723a9991fbf96de734c286cb537cdd15c00b73b8fbe4886d545b099` | Yes |
| `sealed_reference/aa12_reference_result.json` | sanitized local absolute paths | `df4a3683a4c40181399c1ce13221aec34b0537561d117ba0a0b528ff9f8cff3f` | `3454121800800c7534377faa1e7090e12047e85701894d0efdd760a0187f1fe4` | Yes |
| `sealed_reference/aa13_reference_result.json` | sanitized local absolute paths | `4a5c61f97053440a94d338fb7128a7c9b0085fff58b6db24b329781cffcbc570` | `c9811a652368a6627c0b32e16a9c70545593d02eedca892238720e97ab76998a` | Yes |
| `sealed_reference/aa14_reference_result.json` | sanitized local absolute paths | `eaeee7735f1d4672ad2dfd0eac09e73a8d88493e5a9f99aaf3e52cab6b5b5419` | `fd6e802438f687e88a7e01e63df8dbce0f2813f021dae259bfe5b4cc203a27a8` | Yes |
| `sealed_reference/aa15_reference_result.json` | sanitized local absolute paths | `dae9ad537ae57f64ea415239bc8649c1d3a0840f807dd6d93a9176d204e5a1c3` | `e38442af77e7e747a1f82e9407e5a0b95579a72a5422f2bded3fb1a5d0ce2a22` | Yes |
| `sealed_reference/builder_selftest/run_lock.json` | sanitized local absolute paths | `f8df7676610e49cc87e8416343a0a0084386d51d733cdac4267ed887d1e7118e` | `c1eb856af1dca389d3e814c88b7d30f4d2a343540a80579cdab5cc1de4bdc189` | Yes |
| `README_FIRST_JA.md` | updated manifest checksum instruction from excluded PACKAGE_SHA256_MANIFEST.csv to PUBLIC_RELEASE_SHA256_MANIFEST.csv | `52ea6e748fdf7856054393c8f1bf4df242f71c02085d8c2581badf3cf0af62fd` | `46855787e4922873c9e4dbb3f4f4f10d64b134ed84b2163770fca77ebf4daaf5` | Yes |
| `primary_inputs/fixed_context_coupled_source.py` | redacted internal audit/draft filenames with neutral placeholders | `66cd1b32cc979dcd7eaada8f7362bc415de3c365a71b6884a6d7d820e4d87074` | `0c321dd1462dbb91f86518215767db7668d911916e2d1dc20bdc5fac335d355a` | Yes |
| `metadata/PRIMARY_INPUTS_SHA256_MANIFEST.csv` | regenerated primary-inputs manifest matching sanitized primary inputs | `19ad709e6093ced74150e7b3153b34f0e2ac2ebe31f894902abb3a9364985a2a` | `ccf06b891e9211d39c54d7129175d1aac70042b37aa76d800e39e77c11026bab` | Yes |
| `metadata/PRIMARY_INPUTS_SHA256_MANIFEST.csv.sha256` | regenerated sha256 sidecar for PRIMARY_INPUTS_SHA256_MANIFEST.csv | `e9b3a624a7e4e668844c41bbbfabb1c87a798ad6bf8227ebea3e920731e7eaa4` | `ba892c7af0ce65dcc3889281326b136de8d33f5a1265a3ce643d4c062c988102` | Yes |

*Prof. Hata's immutable original archive remains archived read-only offline. A re-sealed upstream manifest omitting __pycache__/*.pyc may be requested later without blocking Ver. 3.0 publication.*
