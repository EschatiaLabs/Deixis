# Changelog

## [0.1.3](https://github.com/EschatiaLabs/Deixis/compare/v0.1.2...v0.1.3) (2027-01-02)


### Bug Fixes

* **bench:** reject duplicate prediction IDs in score commands ([#132](https://github.com/EschatiaLabs/Deixis/issues/132)) ([bd5f98a](https://github.com/EschatiaLabs/Deixis/commit/bd5f98a16275ccbaf1ad350d86d2f1a50db467cc)), closes [#129](https://github.com/EschatiaLabs/Deixis/issues/129)
* **mines:** ignore player flags in hint solver ([#127](https://github.com/EschatiaLabs/Deixis/issues/127)) ([b657e28](https://github.com/EschatiaLabs/Deixis/commit/b657e289d3534d019074fdc8bce5b1b93f79de3f))

## [0.1.2](https://github.com/EschatiaLabs/Deixis/compare/v0.1.1...v0.1.2) (2026-12-27)


### Bug Fixes

* **demo:** give a new Minefield hint after a flag is set or removed ([#125](https://github.com/EschatiaLabs/Deixis/issues/125)) ([2f81828](https://github.com/EschatiaLabs/Deixis/commit/2f81828bb4f7469419e3c9f2049d7038c0ba973c))
* **demo:** localize the loaded frame name ([#123](https://github.com/EschatiaLabs/Deixis/issues/123)) ([7624953](https://github.com/EschatiaLabs/Deixis/commit/762495342ae9abf9814d0dce6528668d15deb1f4))

## [0.1.1](https://github.com/EschatiaLabs/Deixis/compare/v0.1.0...v0.1.1) (2026-12-26)


### Bug Fixes

* **demo:** distinguish accessible game mode link names ([#102](https://github.com/EschatiaLabs/Deixis/issues/102)) ([1923df9](https://github.com/EschatiaLabs/Deixis/commit/1923df9a23b024d3e8bf72c17893523fca57e0cc))
* **demo:** give the browser-model download bar an accessible name ([#120](https://github.com/EschatiaLabs/Deixis/issues/120)) ([aeb787c](https://github.com/EschatiaLabs/Deixis/commit/aeb787c982e474234a1bf4b8f624c6f18a9290ce)), closes [#119](https://github.com/EschatiaLabs/Deixis/issues/119)
* **demo:** handle crlf event stream line endings ([#70](https://github.com/EschatiaLabs/Deixis/issues/70)) ([ff98675](https://github.com/EschatiaLabs/Deixis/commit/ff98675725b0d9ceda5799bb16e9efe3bb8db5ce))
* **demo:** ignore load updates from a model build that is no longer selected ([#92](https://github.com/EschatiaLabs/Deixis/issues/92)) ([d99c415](https://github.com/EschatiaLabs/Deixis/commit/d99c41594b1b0c8aa37221b201f2fcb06439b707))
* **demo:** keep working when browser storage is blocked ([#95](https://github.com/EschatiaLabs/Deixis/issues/95)) ([0aa07cf](https://github.com/EschatiaLabs/Deixis/commit/0aa07cf433582096fbc04c9a40e20d6248a87dea))
* **demo:** localize assistive navigation labels ([#71](https://github.com/EschatiaLabs/Deixis/issues/71)) ([701512b](https://github.com/EschatiaLabs/Deixis/commit/701512bfbe7b55ea5899e66a6bf1ece04bc07f09))
* **demo:** make Live screenshot loading ordered and failure-aware ([#51](https://github.com/EschatiaLabs/Deixis/issues/51)) ([0b0b535](https://github.com/EschatiaLabs/Deixis/commit/0b0b53582d2f4d7b6d1d7d2d2270d822927397c7))
* **demo:** persist selected language in the hash URL ([#101](https://github.com/EschatiaLabs/Deixis/issues/101)) ([f496d17](https://github.com/EschatiaLabs/Deixis/commit/f496d176df2affbcef49f84720be52e2f0ae828c))
* **demo:** preserve multiline answer stream payloads ([#86](https://github.com/EschatiaLabs/Deixis/issues/86)) ([45ba833](https://github.com/EschatiaLabs/Deixis/commit/45ba833008feb0b8fbb909b8c6900ad63d777e23))
* **demo:** reset live retry history when the request changes ([#93](https://github.com/EschatiaLabs/Deixis/issues/93)) ([46ee432](https://github.com/EschatiaLabs/Deixis/commit/46ee4324bd4a55bb190a2168f34ed13f4cec3ea2))
* **demo:** show image-loading errors separately from model failures ([#74](https://github.com/EschatiaLabs/Deixis/issues/74)) ([f05dec6](https://github.com/EschatiaLabs/Deixis/commit/f05dec639c7f85ef60b5fd5c216a660326704d88))
* **demo:** start a fresh deixis turn when a game is reset mid-request ([#96](https://github.com/EschatiaLabs/Deixis/issues/96)) ([2f2b7f3](https://github.com/EschatiaLabs/Deixis/commit/2f2b7f3df2a0edf3f2e921e93ef76da8402ee0df))
* **demo:** switch active game boards to the selected language ([#85](https://github.com/EschatiaLabs/Deixis/issues/85)) ([e434081](https://github.com/EschatiaLabs/Deixis/commit/e43408149e7f9ae6606f3b84a1a8774f90cd977e))
* **demo:** sync the document language with the selected locale ([#84](https://github.com/EschatiaLabs/Deixis/issues/84)) ([0274b8a](https://github.com/EschatiaLabs/Deixis/commit/0274b8afb28115694ee417116c29be484fff750a))
* **harness:** count missing subset predictions as incorrect ([#82](https://github.com/EschatiaLabs/Deixis/issues/82)) ([66f5958](https://github.com/EschatiaLabs/Deixis/commit/66f5958c17c4edf0e42cd150b7070338d254031e))
* **teacher:** pin cutlass to the version vllm requires ([#103](https://github.com/EschatiaLabs/Deixis/issues/103)) ([5620e12](https://github.com/EschatiaLabs/Deixis/commit/5620e12485b0109bbfdbb81efbe2ca8884fe6d78))
* **train:** pin transformers and cutlass to what vllm 0.34.0 allows ([#97](https://github.com/EschatiaLabs/Deixis/issues/97)) ([e749c42](https://github.com/EschatiaLabs/Deixis/commit/e749c42fab4edd8085de00a9cd00589e58c47926))

## 0.1.0 (2026-12-13)


### Bug Fixes

* **data:** make ruff check pass for the data/ lane ([#29](https://github.com/EschatiaLabs/Deixis/issues/29)) ([023e440](https://github.com/EschatiaLabs/Deixis/commit/023e44020d45473e4c6891b1cf90f46c48ad0b32)), closes [#25](https://github.com/EschatiaLabs/Deixis/issues/25)
* **harness:** pin huggingface-hub and make the venusbench image test offline ([#32](https://github.com/EschatiaLabs/Deixis/issues/32)) ([95bdb50](https://github.com/EschatiaLabs/Deixis/commit/95bdb50a0f2cebf3c1548028b9e18d5baee95254))
* **parity:** reject boolean prediction coordinates ([#22](https://github.com/EschatiaLabs/Deixis/issues/22)) ([593cda0](https://github.com/EschatiaLabs/Deixis/commit/593cda0d7a59d5949deebb4618f69530f7a6c9be))
