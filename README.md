# rad

A simple, practical C++20 foundational static library, exposed as the CMake target `rad::rad`.

## Goals

- Provide reusable building blocks for application and tooling development.
- Favor clear APIs, practical utility, and efficient implementations over a large framework.
- Make resource ownership, memory control, and development diagnostics accessible.

## Features

- **Application:** UTF-8 command-line arguments, logging setup, and default error handling.
- **Container:** `SmallVector` for small sequences.
- **Core:** Strings, Unicode, formatting, Base64, hashing, checksums, random numbers, numeric
  utilities, reduced-precision types, and memory management and tracking.
- **Diagnostics:** Exceptions with source locations and stack traces.
- **IO:**
  - Binary and text file I/O, atomic file replacement, and temporary files.
  - `BinaryReader` and `BinaryWriter` for in-memory binary data with explicit byte order.
  - JSON parsing and formatting.
  - JSON Schema compilation and validation (Draft 7, 2019-09, and 2020-12 subsets).
  - Image loading, encoding, conversion, and resizing.
  - ZIP archive reading, creation, updates without recompressing unchanged entries, and safe
    extraction, including Zip64. `ZipWriter::Open` preserves existing entries by default;
    use `ZipWriteMode::Create` or `CreateZip` to replace the entire archive.
    `ZipWriteMode::Append` adds entries in place without copying existing file data. It only
    supports `Add*`; failure or abandonment before `Close()` succeeds can damage the archive.
    `WriteDirectory` merges a tree without removing unrelated files. `ZipReader::Verify`
    checks entry sizes and CRCs without extracting files to disk.
  - Logging.
- **Math:** Vectors, matrices, quaternions, geometry, and 3D transforms and projections.
- **System:**
  - Cross-platform file operations, temporary resource cleanup, and recursive path globbing.
  - User configuration, data, and cache directory discovery.
  - Process output capture, thread utilities, and CPU feature detection.
  - Clocks, stopwatches, and deadlines.

## Build and test

- Requires CMake 3.25+, a C++20 compiler, and the dependencies in [vcpkg.json](vcpkg.json).
- Set `VCPKG_ROOT` to use its toolchain automatically; the first configure installs dependencies.
- Set `-DRAD_ENABLE_ICU=ON` to enable ICU-backed UTF-8 case conversion and comparison. The CMake
  option automatically enables the matching vcpkg manifest feature.
- Tests are enabled by default and download the official JSON Schema test suite during
  configuration, requiring Git and network access. The official suite test requires the
  unified `validation/tests/` directory and its `optional/` subdirectory; a missing directory
  fails the test.

**Single-config** (Ninja, Unix Makefiles), from the repository root using Bash:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

**Multi-config** (Visual Studio, Ninja Multi-Config): omit
`-DCMAKE_BUILD_TYPE=Debug`; add `--config Debug` when building and `-C Debug` when running CTest.
Use the same configuration throughout.

**Runtime outputs** are in `build/bin/` for single-config builds or `build/bin/<Config>/` for
multi-config builds. When running the test executable directly, use that directory as the
working directory to keep logs, temporary files, and other test outputs out of the source tree.

## Benchmarks

- [JsonSchemaBenchmark](benchmarks/): measures JSON Schema compilation and validation performance.
  Use `--filter child_path` for nested objects with long property names, with and without JSON
  Pointer escapes.
  Use `--filter non_finite_path` to compare a finite leaf and a NaN diagnostic under 256
  nested object keys that require JSON Pointer escaping.
  Use `--filter metric_label_batch` to compare `patternProperties` with and without
  `additionalProperties` or `unevaluatedProperties`.
