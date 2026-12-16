#pragma once

#include <rad/Core/FilePath.h>
#include <rad/Core/Result.h>
#include <rad/Core/Span.h>
#include <rad/System/FileSystem.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

namespace rad
{

// Failures specific to the ZIP format. I/O failures keep their std::errc or platform code,
// so compare both kinds directly (e.g. ec == ZipErrc::ChecksumMismatch).
enum class ZipErrc
{
    InvalidArchive = 1, // Not a ZIP archive, or its structure is damaged or inconsistent.
    Unsupported,        // Encryption, multi-volume archives, other methods, or symbolic links.
    ChecksumMismatch,   // The data does not match its CRC-32.
    UnsafeEntryName,    // The name is not a plain relative path; see ZipReader::ExtractAll.
    EntryNotFound,
    DuplicateEntry, // The writer already has an entry at or above this name.
    LimitExceeded,  // A read, extraction, or writer size limit was exceeded.
};

[[nodiscard]] const std::error_category& ZipCategory() noexcept;
[[nodiscard]] std::error_code make_error_code(ZipErrc error) noexcept;

enum class ZipCompression
{
    Store,
    Deflate,
};

// Describes one central directory record. Sizes and the checksum are as declared by the
// archive; reading verifies them. Pass an entry only to the reader it came from.
struct ZipEntry
{
    // UTF-8 with '/' separators; directories end with '/'. Names that are valid UTF-8 are
    // used as is and others are decoded as CP437. '\' is treated as a separator. The name
    // is not otherwise sanitized; only ExtractAll requires it to be safe.
    std::string name;
    std::size_t index = 0; // Position in ZipReader::Entries().
    std::uint64_t compressedSize = 0;
    std::uint64_t uncompressedSize = 0;
    std::uint32_t crc32 = 0;
    // One-second resolution if the archive stores a UTC timestamp. Otherwise the two-second
    // DOS timestamp, interpreted in the local time zone.
    FileTime modifiedTime{};
    std::optional<ZipCompression> compression; // Empty for a method that cannot be read.
    bool isDirectory = false;
    bool isSymlink = false;
    bool isEncrypted = false;
};

// Options for ZipReader::ExtractAll and ExtractFile. Limits default to unlimited; set them
// for untrusted archives.
struct ZipExtractOptions
{
    // Replace existing files and links. Otherwise an existing path reports file_exists.
    bool overwrite = false;
    // Best effort; a failure to set the time does not fail the extraction.
    bool restoreModifiedTime = true;
    // Write a symbolic link entry as a regular file containing the link target path,
    // instead of reporting Unsupported.
    bool extractSymlinksAsFiles = false;
    // Limit on each file's declared uncompressed size, checked before anything is written.
    std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max();

    // The remaining options apply to ExtractAll only.
    // Limit on the total declared uncompressed size of files, checked before anything is
    // written.
    std::uint64_t maxTotalSize = std::numeric_limits<std::uint64_t>::max();
    // Rewrite unsafe names instead of failing: empty, "." and ".." segments are dropped and
    // control characters become '_'. On Windows a leading drive is dropped, forbidden
    // characters become '_', trailing dots and spaces are removed, and device names get a
    // '_' prefix. Entries whose name becomes empty are skipped. Distinct entries can map to
    // the same path, which then follows the overwrite option.
    bool sanitizeEntryNames = false;
};

// Reads a ZIP archive, including Zip64. Entries are stored or deflated. Move-only;
// concurrent use of one reader is not supported. Operations on a closed reader report
// bad_file_descriptor.
class ZipReader
{
public:
    ZipReader() noexcept;
    ~ZipReader() noexcept;

    ZipReader(const ZipReader&) = delete;
    ZipReader& operator=(const ZipReader&) = delete;

    ZipReader(ZipReader&& other) noexcept;
    ZipReader& operator=(ZipReader&& other) noexcept;

    // Reads the central directory once. On failure the reader keeps its current archive.
    [[nodiscard]] Result<void> Open(const FilePath& path) noexcept;
    // The bytes are not copied and must outlive the reader or its next Open or Close.
    [[nodiscard]] Result<void> OpenMemory(Span<const std::byte> archive) noexcept;
    void Close() noexcept;
    [[nodiscard]] bool IsOpen() const noexcept;

    // In central directory order; valid until the reader is closed, reopened, or destroyed.
    [[nodiscard]] Span<const ZipEntry> Entries() const noexcept;
    // Exact, case-sensitive match. If the archive repeats a name, returns the last entry.
    [[nodiscard]] const ZipEntry* Find(std::string_view name) const noexcept;

    // Decompress one entry into memory and verify its size and CRC-32. The entry must come
    // from this reader's Entries() or Find(); one that does not match reports
    // invalid_argument. maxEntrySize limits the declared uncompressed bytes and defaults to
    // unlimited; set it for untrusted archives. Exceeding it reports LimitExceeded before
    // allocation; a size that cannot result from the compressed data is also rejected
    // without allocating. No entry yields more than declared.
    [[nodiscard]] Result<std::vector<std::byte>> ReadBytes(
        const ZipEntry& entry,
        std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max()) noexcept;
    [[nodiscard]] Result<std::vector<std::byte>> ReadBytes(
        std::string_view name,
        std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max()) noexcept;
    // Returns the raw bytes as a string, without encoding validation or newline conversion.
    [[nodiscard]] Result<std::string> ReadText(
        const ZipEntry& entry,
        std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max()) noexcept;
    [[nodiscard]] Result<std::string> ReadText(
        std::string_view name,
        std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max()) noexcept;

    // Stream and check sizes and CRC-32 without extracting to disk or retaining the data.
    // Verify() checks all entries in directory order and stops at the first error.
    [[nodiscard]] Result<void> Verify() noexcept;
    [[nodiscard]] Result<void> Verify(const ZipEntry& entry) noexcept;

    // Streams one entry to a file whose parent directory exists, ignoring the entry name.
    // The entry must come from this reader, as for ReadBytes. Exceeding maxEntrySize reports
    // LimitExceeded without changing the destination. Other extraction failures remove any
    // partial file. Directory entries report is_a_directory.
    [[nodiscard]] Result<void> ExtractFile(
        const ZipEntry& entry, const FilePath& destinationFile,
        const ZipExtractOptions& options = {}) noexcept;
    [[nodiscard]] Result<void> ExtractFile(
        std::string_view name, const FilePath& destinationFile,
        const ZipExtractOptions& options = {}) noexcept;

    // Extracts every entry below the destination, creating it if needed. Before anything is
    // written, the limits are checked and each entry must be readable and have a safe name:
    // a relative path of non-empty segments other than "." and "..", without control
    // characters. On Windows a segment must also be a valid, non-reserved file name.
    // Symbolic link entries report Unsupported. The options can relax both rules.
    // Existing symbolic links below the destination are never followed: a link in place of a
    // directory reports not_a_directory, and a link in place of a file is replaced or reports
    // file_exists. The executable bit is restored on POSIX; other metadata is not.
    // If extraction fails part way, entries already extracted are kept. This is not safe
    // against other processes changing the destination concurrently. The limits do not
    // limit central directory parsing during Open.
    [[nodiscard]] Result<void> ExtractAll(
        const FilePath& destinationDirectory, const ZipExtractOptions& options = {}) noexcept;

private:
    friend class ZipWriter;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
}; // class ZipReader

enum class ZipWriteMode
{
    Update, // Keep existing entries, copying unchanged data without recompression.
    Create, // Start from scratch, replacing any existing file on successful Close().
    Append, // Add entries in place. Failure or abandonment can damage the archive.
};

struct ZipWriteOptions
{
    ZipCompression compression = ZipCompression::Deflate;
    int level = 6; // Deflate effort from 1 (fastest) to 9 (smallest).
};

// Creates or updates a ZIP archive, switching to Zip64 where sizes require it. Update and
// Create use a temporary file next to the destination and replace it only when Close()
// succeeds, so a failed or abandoned writer leaves the destination untouched. Replacement
// follows File::WriteBytes: at most 0600 on POSIX, and no crash durability guarantee.
//
// Append writes directly over the existing central directory without copying old payloads.
// Only Add* is supported; Write* and Remove report operation_not_supported. Once writing
// starts, failure or abandoning the writer before a successful Close() can corrupt the ZIP.
//
// The first failed modification invalidates the archive: later modifications and Close() return the
// same error. Move-only; concurrent use is not supported.
// Operations on a closed writer report bad_file_descriptor.
class ZipWriter
{
public:
    ZipWriter() noexcept;
    // Discards pending work without finalizing the archive. Cannot undo in-place writes.
    ~ZipWriter() noexcept;

    ZipWriter(const ZipWriter&) = delete;
    ZipWriter& operator=(const ZipWriter&) = delete;

    ZipWriter(ZipWriter&& other) noexcept;
    ZipWriter& operator=(ZipWriter&& other) noexcept;

    // All modes create a missing archive. Update and Append require unique, writer-compatible
    // names and supported entries. Update writes both local records and the central directory
    // in the original central directory order, copying unchanged data without CRC verification.
    // Replacements keep their positions. New entries, including removed names added again,
    // follow in insertion order. Neither Update nor Append rewrites an unmodified
    // existing archive. The parent directory must exist. An invalid mode, level or path reports
    // invalid_argument, and an existing directory is_a_directory. On failure the writer
    // keeps its current archive; on success an unfinished one is discarded.
    [[nodiscard]] Result<void> Open(
        const FilePath& path, ZipWriteMode mode = ZipWriteMode::Update,
        const ZipWriteOptions& options = {}) noexcept;
    // Finishes the archive. Always leaves the writer closed.
    [[nodiscard]] Result<void> Close() noexcept;
    [[nodiscard]] bool IsOpen() const noexcept;
    // Includes pending changes, but not implicit parent directories. A trailing '/' matches
    // only a directory. A closed writer has no entries.
    [[nodiscard]] bool Contains(std::string_view entryName) const noexcept;

    // Entry names are UTF-8 relative paths with '/' separators: non-empty segments other
    // than "." and "..", without '\' or control characters, at most 65535 bytes. Other names
    // report UnsafeEntryName, or illegal_byte_sequence if not UTF-8. A name can be added
    // only if absent and cannot also be a directory of another entry.
    [[nodiscard]] Result<void> AddBytes(
        std::string_view entryName, Span<const std::byte> content) noexcept;
    [[nodiscard]] Result<void> AddText(
        std::string_view entryName, std::string_view content) noexcept;
    // Streams a regular file, following symlinks, and records its modification time and
    // POSIX permissions. A source that grows meanwhile is stored up to its initial size.
    [[nodiscard]] Result<void> AddFile(std::string_view entryName, const FilePath& source) noexcept;
    // Add a directory entry without reading a source tree. A trailing '/' is optional.
    // An existing directory entry is left unchanged.
    [[nodiscard]] Result<void> AddDirectory(std::string_view entryName) noexcept;
    // Adds a directory tree below entryPrefix, or at the archive root if it is empty.
    // Entries are written in byte order of their UTF-8 names, directories before their
    // contents, so equal trees produce equal entry lists. Empty directories are kept.
    // Directory links are not descended into, and links to files are followed. Other
    // non-regular files and the archive being written are skipped.
    [[nodiscard]] Result<void> AddDirectory(
        std::string_view entryPrefix, const FilePath& source) noexcept;

    // Like Add*, but replace an existing file of the same name.
    [[nodiscard]] Result<void> WriteBytes(
        std::string_view entryName, Span<const std::byte> content) noexcept;
    [[nodiscard]] Result<void> WriteText(
        std::string_view entryName, std::string_view content) noexcept;
    [[nodiscard]] Result<void> WriteFile(
        std::string_view entryName, const FilePath& source) noexcept;
    // Like AddDirectory(prefix, source), but replace matching files. Entries absent from
    // the source tree are retained. File/directory conflicts still fail.
    [[nodiscard]] Result<void> WriteDirectory(
        std::string_view entryPrefix, const FilePath& source) noexcept;
    // Remove a file or an empty directory (with an optional trailing slash).
    // A missing entry reports EntryNotFound.
    [[nodiscard]] Result<void> Remove(std::string_view entryName) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
}; // class ZipWriter

// Creates an archive from a directory's contents, or from one file stored under its name.
// Always uses ZipWriteMode::Create.
[[nodiscard]] Result<void> CreateZip(
    const FilePath& archive, const FilePath& source, const ZipWriteOptions& options = {}) noexcept;
// Opens an archive and extracts it with ZipReader::ExtractAll.
[[nodiscard]] Result<void> ExtractZip(
    const FilePath& archive, const FilePath& destinationDirectory,
    const ZipExtractOptions& options = {}) noexcept;

} // namespace rad

template <>
struct std::is_error_code_enum<rad::ZipErrc> : std::true_type
{
};
