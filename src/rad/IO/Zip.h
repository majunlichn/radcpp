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
// archive; reading verifies them.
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

struct ZipExtractOptions
{
    // Replace existing files and links. Otherwise an existing path reports file_exists.
    bool overwrite = false;
    // Best effort; a failure to set the time does not fail the extraction.
    bool restoreModifiedTime = true;
    // Limit on each file's declared uncompressed size, checked before anything is written.
    std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max();
    // Limits on the total declared uncompressed size of files and the number of entries,
    // including directories. Checked before anything is written.
    std::uint64_t maxTotalSize = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t maxEntryCount = std::numeric_limits<std::uint64_t>::max();
    // The next two options trade strictness for the leniency of Python's zipfile.
    // Rewrite unsafe names instead of failing: empty, "." and ".." segments are dropped and
    // control characters become '_'. On Windows a leading drive is dropped, forbidden
    // characters become '_', trailing dots and spaces are removed, and device names get a
    // '_' prefix. Entries whose name becomes empty are skipped. Distinct entries can map to
    // the same path, which then follows the overwrite option.
    bool sanitizeEntryNames = false;
    // Write a symbolic link entry as a regular file containing the link target path.
    bool extractSymlinksAsFiles = false;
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

    // Decompress one entry into memory and verify its size and CRC-32. The entry is a value
    // description: index and name locate it in this reader, even if it was obtained from
    // another reader. A mismatched index or name reports invalid_argument. maxEntrySize limits
    // the declared uncompressed bytes and defaults to unlimited; set it for untrusted archives.
    // Exceeding it reports LimitExceeded before allocation; a size that cannot result from the
    // compressed data is also rejected without allocating. No entry yields more than declared.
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

    // Streams one entry to a file whose parent directory exists, ignoring the entry name.
    // Entry matching follows ReadBytes. Exceeding maxEntrySize reports LimitExceeded without
    // changing the destination. Other extraction failures remove any partial file.
    // Directory entries report is_a_directory.
    [[nodiscard]] Result<void> ExtractFile(
        const ZipEntry& entry, const FilePath& destinationFile, bool overwrite = false,
        std::uint64_t maxEntrySize = std::numeric_limits<std::uint64_t>::max()) noexcept;

    // Extracts every entry below the destination, creating it if needed. Before anything is
    // written, the limits are checked and each entry must be readable and have a safe name:
    // a relative path of non-empty segments other than "." and "..", without control
    // characters. On Windows a segment must also be a valid, non-reserved file name.
    // Symbolic link entries report Unsupported. The options can relax both rules.
    // Existing symbolic links below the destination are never followed: a link in place of a
    // directory reports not_a_directory, and a link in place of a file is replaced or reports
    // file_exists. The executable bit is restored on POSIX; other metadata is not.
    // If extraction fails part way, entries already extracted are kept. This is not safe
    // against other processes changing the destination concurrently. Limits default to
    // unlimited and do not limit central directory parsing during Open.
    [[nodiscard]] Result<void> ExtractAll(
        const FilePath& destinationDirectory, const ZipExtractOptions& options = {}) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
}; // class ZipReader

struct ZipWriteOptions
{
    ZipCompression compression = ZipCompression::Deflate;
    int level = 6; // Deflate effort from 1 (fastest) to 9 (smallest).
};

// Writes a new ZIP archive, switching to Zip64 where sizes require it. The archive is
// written to a temporary file next to the destination and replaces it only when Close()
// succeeds, so a failed or abandoned writer leaves the destination untouched. Replacement
// follows File::WriteBytes: at most 0600 on POSIX, and no crash durability guarantee.
//
// The first failed Add* call invalidates the archive: later calls and Close() return the
// same error and nothing is committed. Move-only; concurrent use is not supported.
// Operations on a closed writer report bad_file_descriptor.
class ZipWriter
{
public:
    ZipWriter() noexcept;
    // Discards the archive unless Close() was called.
    ~ZipWriter() noexcept;

    ZipWriter(const ZipWriter&) = delete;
    ZipWriter& operator=(const ZipWriter&) = delete;

    ZipWriter(ZipWriter&& other) noexcept;
    ZipWriter& operator=(ZipWriter&& other) noexcept;

    // The parent directory must exist. An unsupported level or destination reports
    // invalid_argument, and an existing directory is_a_directory. On failure the writer
    // keeps its current archive; on success an unfinished one is discarded.
    [[nodiscard]] Result<void> Open(
        const FilePath& path, const ZipWriteOptions& defaults = {}) noexcept;
    // Finishes the archive and replaces the destination. Always leaves the writer closed.
    [[nodiscard]] Result<void> Close() noexcept;
    [[nodiscard]] bool IsOpen() const noexcept;

    // Entry names are UTF-8 relative paths with '/' separators: non-empty segments other
    // than "." and "..", without '\' or control characters, at most 65535 bytes. Other names
    // report UnsafeEntryName, or illegal_byte_sequence if not UTF-8. A name can be added
    // once and cannot also be a directory of another entry.
    [[nodiscard]] Result<void> AddBytes(
        std::string_view entryName, Span<const std::byte> content) noexcept;
    [[nodiscard]] Result<void> AddText(
        std::string_view entryName, std::string_view content) noexcept;
    // Streams a regular file, following symlinks, and records its modification time and
    // POSIX permissions. A source that grows meanwhile is stored up to its initial size.
    [[nodiscard]] Result<void> AddFile(std::string_view entryName, const FilePath& source) noexcept;
    // Adds a directory tree below entryPrefix, or at the archive root if it is empty.
    // Entries are written in byte order of their UTF-8 names, directories before their
    // contents, so equal trees produce equal entry lists. Empty directories are kept.
    // Directory links are not descended into, and links to files are followed. Other
    // non-regular files and the archive being written are skipped.
    [[nodiscard]] Result<void> AddDirectory(
        std::string_view entryPrefix, const FilePath& source) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
}; // class ZipWriter

// Creates an archive from a directory's contents, or from one file stored under its name.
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
