#include <rad/IO/Zip.h>

#include "Private/Zip/ZipEntryName.h"
#include "Private/Zip/ZipEntryTable.h"
#include "Private/Zip/ZipError.h"
#include "Private/Zip/ZipStream.h"

#include <rad/Core/Platform.h>
#include <rad/Core/Unicode.h>
#include <rad/IO/File.h>
#include <rad/System/OS.h>
#include <rad/System/Private/Temporary/TemporaryPath.h>

#include <boost/locale/encoding_utf.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include <mz.h>
#include <mz_strm.h>
#include <mz_zip.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <functional>
#include <new>
#include <stdexcept>
#include <utility>

namespace rad
{
namespace
{

constexpr std::size_t TransferBufferSize = 256 * 1024;
// minizip-ng transfers at most INT32_MAX bytes per call.
constexpr std::size_t MaximumTransferSize = std::size_t{1} << 30;
// Deflate cannot expand data by more than this factor.
constexpr std::uint64_t MaximumDeflateRatio = 1032;
constexpr std::uint64_t CentralHeaderSize = 46;
// minizip-ng keeps the central directory in memory and addresses it with 32-bit offsets.
constexpr std::uint64_t MaximumCentralDirectorySize = std::uint64_t{1} << 30;
constexpr std::uint16_t ExtendedTimestampId = 0x5455;
// DOS timestamps cover 1980 through 2107 in local time; stay a day inside that range.
constexpr std::int64_t MinimumDosUnixTime = 315619200;
constexpr std::int64_t MaximumDosUnixTime = 4354732799;

#if defined(RAD_OS_WINDOWS)
constexpr bool UseWindowsNameRules = true;
constexpr std::uint16_t VersionMadeBy = (MZ_HOST_SYSTEM_MSDOS << 8) | 45;
#else
constexpr bool UseWindowsNameRules = false;
// Most tools read POSIX permissions only from archives marked as made on Unix.
constexpr std::uint16_t VersionMadeBy = (MZ_HOST_SYSTEM_UNIX << 8) | 45;
#endif

class ZipErrorCategory final : public std::error_category
{
public:
    [[nodiscard]] const char* name() const noexcept override { return "rad.zip"; }

    [[nodiscard]] std::string message(int value) const override
    {
        switch (static_cast<ZipErrc>(value))
        {
        case ZipErrc::InvalidArchive:
            return "invalid or damaged ZIP archive";
        case ZipErrc::Unsupported:
            return "unsupported ZIP feature";
        case ZipErrc::ChecksumMismatch:
            return "ZIP entry checksum mismatch";
        case ZipErrc::UnsafeEntryName:
            return "unsafe ZIP entry name";
        case ZipErrc::EntryNotFound:
            return "ZIP entry not found";
        case ZipErrc::DuplicateEntry:
            return "duplicate ZIP entry";
        case ZipErrc::LimitExceeded:
            return "ZIP size limit exceeded";
        }
        return "unknown ZIP error";
    }
}; // class ZipErrorCategory

using detail::MakeZipError;

void EnsureTransferBuffer(std::vector<std::byte>& buffer, std::uint64_t size)
{
    const auto required =
        static_cast<std::size_t>(std::min<std::uint64_t>(size, TransferBufferSize));
    if (buffer.size() < required)
    {
        buffer.resize(required);
    }
}

[[nodiscard]] auto ZipFailure(
    std::error_code code, std::string_view name = {}, const FilePath& path = {}) noexcept
{
    return Failure(MakeZipError(code, name, path));
}

[[nodiscard]] auto ZipFailure(
    std::errc code, std::string_view name = {}, const FilePath& path = {}) noexcept
{
    return ZipFailure(std::make_error_code(code), name, path);
}

template <typename T>
[[nodiscard]] ZipResult<T> WithContext(
    Result<T> result, std::string_view name, const FilePath& path = {}) noexcept
{
    if (!result)
    {
        return ZipFailure(result.error(), name, path);
    }
    if constexpr (std::is_void_v<T>)
    {
        return Success();
    }
    else
    {
        return Success(std::move(result).value());
    }
}

// Preserve more specific errors from nested ZIP operations.
template <typename Function>
[[nodiscard]] auto Guarded(
    Function&& function, std::string_view name = {}, const FilePath& path = {}) noexcept
    -> ZipResult<typename decltype(function())::value_type>
{
    try
    {
        if constexpr (std::is_same_v<typename decltype(function())::error_type, ZipError>)
        {
            return function();
        }
        else
        {
            return WithContext(function(), name, path);
        }
    }
    catch (const std::system_error& error)
    {
        return ZipFailure(error.code(), name, path);
    }
    catch (const std::bad_alloc&)
    {
        return ZipFailure(std::errc::not_enough_memory, name, path);
    }
    catch (const std::length_error&)
    {
        return ZipFailure(std::errc::value_too_large, name, path);
    }
}

[[nodiscard]] bool IsValidPath(const FilePath& path) noexcept
{
    return !path.empty() &&
           path.native().find(FilePath::value_type{}) == FilePath::string_type::npos;
}

// A latched stream error is the real cause of whatever status minizip-ng reports.
[[nodiscard]] std::error_code ReadError(
    const detail::ZipStream& stream, std::int32_t status) noexcept
{
    if (stream.Error())
    {
        return stream.Error();
    }
    switch (status)
    {
    case MZ_MEM_ERROR:
        return std::make_error_code(std::errc::not_enough_memory);
    case MZ_CRC_ERROR:
        return ZipErrc::ChecksumMismatch;
    case MZ_SUPPORT_ERROR:
    case MZ_PASSWORD_ERROR:
    case MZ_CRYPT_ERROR:
        return ZipErrc::Unsupported;
    default:
        return ZipErrc::InvalidArchive;
    }
}

[[nodiscard]] std::error_code WriteError(
    const detail::ZipStream& stream, std::int32_t status) noexcept
{
    if (stream.Error())
    {
        return stream.Error();
    }
    return std::make_error_code(
        status == MZ_MEM_ERROR ? std::errc::not_enough_memory : std::errc::io_error);
}

[[nodiscard]] std::int64_t ToUnixTime(FileTime time) noexcept
{
    using namespace std::chrono;
#if defined(_MSVC_STL_VERSION)
    // The MSVC file clock counts from 1601. Its standard conversions consult the leap second
    // database, which FILETIME values do not need.
    return floor<seconds>(time.time_since_epoch()).count() - 11644473600;
#else
    return floor<seconds>(file_clock::to_sys(time)).time_since_epoch().count();
#endif
}

[[nodiscard]] FileTime ToFileTime(std::int64_t unixTime) noexcept
{
    using namespace std::chrono;
#if defined(_MSVC_STL_VERSION)
    return FileTime{seconds{unixTime + 11644473600}};
#else
    const sys_seconds systemTime{seconds{unixTime}};
    return time_point_cast<FileTime::duration>(file_clock::from_sys(systemTime));
#endif
}

// Finds the UTC modification time in an Info-ZIP extended timestamp extra field.
[[nodiscard]] std::optional<std::int64_t> FindExtendedTimestamp(
    const std::uint8_t* extra, std::size_t size) noexcept
{
    std::size_t offset = 0;
    while (size - offset >= 4)
    {
        const auto id = static_cast<std::uint16_t>(extra[offset] | (extra[offset + 1] << 8));
        const std::size_t length = extra[offset + 2] | (extra[offset + 3] << 8);
        offset += 4;
        if (length > size - offset)
        {
            break;
        }
        if (id == ExtendedTimestampId && length >= 5 && (extra[offset] & 1) != 0)
        {
            const auto seconds = static_cast<std::uint32_t>(extra[offset + 1]) |
                                 (static_cast<std::uint32_t>(extra[offset + 2]) << 8) |
                                 (static_cast<std::uint32_t>(extra[offset + 3]) << 16) |
                                 (static_cast<std::uint32_t>(extra[offset + 4]) << 24);
            return static_cast<std::int32_t>(seconds);
        }
        offset += length;
    }
    return std::nullopt;
}

[[nodiscard]] Result<std::string> NameToUtf8(const FilePath& name)
{
    try
    {
        return Success(ToUtf8(name));
    }
    catch (const boost::locale::conv::conversion_error&)
    {
        return Failure(std::errc::illegal_byte_sequence);
    }
}

using DirectorySet = boost::unordered_flat_set<std::string, detail::ZipNameHash, std::equal_to<>>;

// Creates each missing directory of a relative '/'-separated path below root. Existing
// components must be real directories, so a link is never traversed.
[[nodiscard]] ZipResult<void> EnsureDirectories(
    const FilePath& root, std::string_view directory, DirectorySet& ensured,
    std::string_view entryName)
{
    if (ensured.contains(directory))
    {
        return Success();
    }
    for (auto end = directory.find('/');; end = directory.find('/', end + 1))
    {
        const auto prefix = directory.substr(0, end);
        if (!ensured.contains(prefix))
        {
            const auto path = root / MakeFilePath(prefix);
            std::error_code error;
            const auto status = std::filesystem::symlink_status(path, error);
            if (status.type() == FileType::not_found)
            {
                std::filesystem::create_directory(path, error);
                if (error)
                {
                    return ZipFailure(error, entryName, path);
                }
            }
            else if (status.type() == FileType::none)
            {
                return ZipFailure(error, entryName, path);
            }
            else if (status.type() != FileType::directory)
            {
                return ZipFailure(std::errc::not_a_directory, entryName, path);
            }
            ensured.emplace(prefix);
        }
        if (end == std::string_view::npos)
        {
            return Success();
        }
    }
}

} // namespace

const std::error_category& ZipCategory() noexcept
{
    static const ZipErrorCategory category;
    return category;
}

std::error_code make_error_code(ZipErrc error) noexcept
{
    return {static_cast<int>(error), ZipCategory()};
}

ZipError detail::MakeZipError(
    std::error_code code, std::string_view name, const FilePath& path) noexcept
{
    try
    {
        return {code, std::string(name), path};
    }
    catch (const std::bad_alloc&)
    {
        return {code, {}, {}};
    }
    catch (const std::length_error&)
    {
        return {code, {}, {}};
    }
}

std::string FormatZipError(const ZipError& error)
{
    auto message = error.code.message();
    if (!error.entryName.empty())
    {
        message += ": entry '" + error.entryName + "'";
    }
    if (!error.path.empty())
    {
        message += error.entryName.empty() ? ": path '" : ", path '";
        const auto path = NameToUtf8(error.path);
        message += path ? path.value() : "<invalid encoding>";
        message += '\'';
    }
    return message;
}

////////////////////////////////////////////////////////////////////////////////
// ZipReader
////////////////////////////////////////////////////////////////////////////////

struct ZipReader::Impl
{
    struct Record
    {
        std::int64_t directoryPosition = 0;
        bool isExecutable = false;
    };

    explicit Impl(const ZipLimits& limits = {}) noexcept : m_limits(limits) {}

    ~Impl() noexcept
    {
        if (m_zipHandle != nullptr)
        {
            mz_zip_close(m_zipHandle);
            mz_zip_delete(&m_zipHandle);
        }
    }

    [[nodiscard]] ZipResult<void> LoadFile(const FilePath& path, FileAccess access);
    [[nodiscard]] ZipResult<void> Load();
    void AppendEntry(const mz_zip_file& info);
    [[nodiscard]] Result<std::size_t> Locate(const ZipEntry& entry) const noexcept;

    // Fails for an entry that cannot be read or whose declared sizes are impossible.
    [[nodiscard]] Result<void> CheckEntry(std::size_t index) const noexcept;
    [[nodiscard]] Result<void> CheckExtractableEntry(
        std::size_t index, const ZipExtractOptions& options) const noexcept;
    [[nodiscard]] Result<void> OpenEntry(std::size_t index) noexcept;
    [[nodiscard]] Result<void> FinishEntry(std::size_t index) noexcept;
    template <typename Target>
    [[nodiscard]] Result<void> Decompress(std::size_t index, Target&& target);
    template <typename Container>
    [[nodiscard]] Result<Container> ReadWhole(std::size_t index);
    template <typename Sink>
    [[nodiscard]] Result<void> StreamEntry(std::size_t index, const Sink& sink);
    [[nodiscard]] Result<void> ExtractToFile(
        std::size_t index, const FilePath& path, const ZipExtractOptions& options);
    [[nodiscard]] ZipResult<void> ExtractAll(
        const FilePath& root, const ZipExtractOptions& options);

    ZipLimits m_limits;
    detail::ZipStream m_stream;
    void* m_zipHandle = nullptr;
    std::vector<ZipEntry> m_entries;
    std::vector<Record> m_records;
    // Views into m_entries, which never changes after loading.
    boost::unordered_flat_map<std::string_view, std::size_t, detail::ZipNameHash, std::equal_to<>>
        m_index;
    std::vector<std::byte> m_buffer;
}; // struct ZipReader::Impl

ZipResult<void> ZipReader::Impl::LoadFile(const FilePath& path, FileAccess access)
{
    File file;
    if (auto opened = file.Open(path, access); !opened)
    {
        return ZipFailure(opened.error(), {}, path);
    }
    const auto size = file.Size();
    if (!size)
    {
        return ZipFailure(size.error(), {}, path);
    }
    m_stream.Attach(std::move(file), size.value());
    return Load();
}

ZipResult<void> ZipReader::Impl::Load()
{
    const auto& path = m_stream.Path();
    m_zipHandle = mz_zip_create();
    if (m_zipHandle == nullptr)
    {
        return ZipFailure(std::errc::not_enough_memory, {}, path);
    }
    if (const auto status = mz_zip_open(m_zipHandle, m_stream.Handle(), MZ_OPEN_MODE_READ);
        status != MZ_OK)
    {
        return ZipFailure(ReadError(m_stream, status), {}, path);
    }
    std::uint32_t directoryDisk = 0;
    mz_zip_get_disk_number_with_cd(m_zipHandle, &directoryDisk);
    if (directoryDisk != 0)
    {
        return ZipFailure(ZipErrc::Unsupported, {}, path);
    }

    // Stop at the declared count so that data between the directory and its end record is
    // tolerated. The count is untrusted, so reserve no more than the archive could hold.
    std::uint64_t declaredCount = 0;
    mz_zip_get_number_entry(m_zipHandle, &declaredCount);
    if (declaredCount > m_limits.maxEntries)
    {
        return ZipFailure(ZipErrc::LimitExceeded, {}, path);
    }
    const auto capacity = std::min(declaredCount, m_stream.Size() / CentralHeaderSize);
    m_entries.reserve(static_cast<std::size_t>(capacity));
    m_records.reserve(static_cast<std::size_t>(capacity));

    auto remainingNameBytes = m_limits.maxTotalNameBytes;
    auto status = declaredCount == 0 ? MZ_OK : mz_zip_goto_first_entry(m_zipHandle);
    while (status == MZ_OK && m_entries.size() < declaredCount)
    {
        mz_zip_file* info = nullptr;
        status = mz_zip_entry_get_info(m_zipHandle, &info);
        if (status != MZ_OK)
        {
            break;
        }
        AppendEntry(*info);
        const auto nameBytes = m_entries.back().name.size();
        if (nameBytes > remainingNameBytes)
        {
            return ZipFailure(ZipErrc::LimitExceeded, m_entries.back().name, path);
        }
        remainingNameBytes -= nameBytes;
        if (m_entries.size() < declaredCount)
        {
            status = mz_zip_goto_next_entry(m_zipHandle);
        }
    }
    if (status != MZ_OK)
    {
        return ZipFailure(ReadError(m_stream, status), {}, path);
    }

    m_index.reserve(m_entries.size());
    for (const auto& entry : m_entries)
    {
        m_index.insert_or_assign(entry.name, entry.index);
    }
    return Success();
}

void ZipReader::Impl::AppendEntry(const mz_zip_file& info)
{
    ZipEntry entry;
    entry.name = detail::DecodeZipEntryName({info.filename, info.filename_size});
    entry.index = m_entries.size();
    entry.compressedSize = static_cast<std::uint64_t>(info.compressed_size);
    entry.uncompressedSize = static_cast<std::uint64_t>(info.uncompressed_size);
    entry.crc32 = info.crc;
    const auto extendedTime = FindExtendedTimestamp(info.extrafield, info.extrafield_size);
    entry.modifiedTime =
        ToFileTime(extendedTime ? *extendedTime : static_cast<std::int64_t>(info.modified_date));
    if (info.compression_method == MZ_COMPRESS_METHOD_STORE)
    {
        entry.compression = ZipCompression::Store;
    }
    else if (info.compression_method == MZ_COMPRESS_METHOD_DEFLATE)
    {
        entry.compression = ZipCompression::Deflate;
    }
    entry.isSymlink = mz_zip_entry_is_symlink(m_zipHandle) == MZ_OK;
    entry.isDirectory = !entry.isSymlink && mz_zip_entry_is_dir(m_zipHandle) == MZ_OK;
    entry.isEncrypted = (info.flag & MZ_ZIP_FLAG_ENCRYPTED) != 0;
    if (entry.isDirectory && !entry.name.ends_with('/'))
    {
        entry.name.push_back('/');
    }

    Record record;
    record.directoryPosition = mz_zip_get_entry(m_zipHandle);
    const auto host = MZ_HOST_SYSTEM(info.version_madeby);
    record.isExecutable = (host == MZ_HOST_SYSTEM_UNIX || host == MZ_HOST_SYSTEM_OSX_DARWIN) &&
                          ((info.external_fa >> 16) & 0111) != 0;

    m_entries.push_back(std::move(entry));
    m_records.push_back(record);
}

Result<std::size_t> ZipReader::Impl::Locate(const ZipEntry& entry) const noexcept
{
    if (entry.index >= m_entries.size() || m_entries[entry.index].name != entry.name)
    {
        return Failure(std::errc::invalid_argument);
    }
    return Success(entry.index);
}

Result<void> ZipReader::Impl::CheckEntry(std::size_t index) const noexcept
{
    const auto& entry = m_entries[index];
    if (entry.uncompressedSize > m_limits.maxEntrySize)
    {
        return Failure(make_error_code(ZipErrc::LimitExceeded));
    }
    if (entry.isEncrypted || !entry.compression)
    {
        return Failure(make_error_code(ZipErrc::Unsupported));
    }
    // Reject sizes that the compressed data cannot produce before anything is allocated.
    const bool plausible =
        entry.compressedSize <= m_stream.Size() &&
        (*entry.compression == ZipCompression::Store
             ? entry.uncompressedSize == entry.compressedSize
             : entry.uncompressedSize / MaximumDeflateRatio <= entry.compressedSize);
    if (!plausible)
    {
        return Failure(make_error_code(ZipErrc::InvalidArchive));
    }
    return Success();
}

Result<void> ZipReader::Impl::OpenEntry(std::size_t index) noexcept
{
    if (auto checked = CheckEntry(index); !checked)
    {
        return checked;
    }
    auto status = mz_zip_goto_entry(m_zipHandle, m_records[index].directoryPosition);
    if (status == MZ_OK)
    {
        status = mz_zip_entry_read_open(m_zipHandle, 0, nullptr);
    }
    if (status != MZ_OK)
    {
        return Failure(ReadError(m_stream, status));
    }
    return Success();
}

// Call after the declared uncompressed size has been read.
Result<void> ZipReader::Impl::FinishEntry(std::size_t index) noexcept
{
    const auto& entry = m_entries[index];
    std::int32_t excess = 0;
    if (entry.compressedSize != 0)
    {
        // Also lets the decompressor consume the end of its stream.
        std::byte extra{};
        excess = mz_zip_entry_read(m_zipHandle, &extra, 1);
    }
    // minizip-ng verifies the CRC only if the entry consumed exactly its compressed size.
    std::int64_t consumedSize = -1;
    if (void* compressStream = nullptr;
        mz_zip_entry_get_compress_stream(m_zipHandle, &compressStream) == MZ_OK)
    {
        mz_stream_get_prop_int64(compressStream, MZ_STREAM_PROP_TOTAL_IN, &consumedSize);
    }
    const auto status = mz_zip_entry_close(m_zipHandle);

    if (excess < 0 || status != MZ_OK)
    {
        return Failure(ReadError(m_stream, excess < 0 ? excess : status));
    }
    if (m_stream.Error())
    {
        return Failure(m_stream.Error());
    }
    if (excess > 0 || consumedSize != static_cast<std::int64_t>(entry.compressedSize))
    {
        return Failure(make_error_code(ZipErrc::InvalidArchive));
    }
    return Success();
}

// Target provides Next(remaining), the buffer for the next chunk, and Commit(chunk).
template <typename Target>
Result<void> ZipReader::Impl::Decompress(std::size_t index, Target&& target)
{
    if (auto opened = OpenEntry(index); !opened)
    {
        return opened;
    }
    struct EntryCloser
    {
        void* m_zipHandle;

        ~EntryCloser() noexcept
        {
            if (m_zipHandle != nullptr)
            {
                mz_zip_entry_close(m_zipHandle);
            }
        }
    } closer{m_zipHandle};

    auto remaining = m_entries[index].uncompressedSize;
    while (remaining > 0)
    {
        const Span<std::byte> buffer = target.Next(remaining);
        const auto request = static_cast<std::int32_t>(
            std::min<std::uint64_t>({buffer.size(), remaining, MaximumTransferSize}));
        const auto count = mz_zip_entry_read(m_zipHandle, buffer.data(), request);
        if (count <= 0)
        {
            // The data ended before the declared size.
            return Failure(ReadError(m_stream, count));
        }
        if (auto committed = target.Commit(buffer.first(static_cast<std::size_t>(count)));
            !committed)
        {
            return committed;
        }
        remaining -= static_cast<std::uint64_t>(count);
    }
    closer.m_zipHandle = nullptr;
    return FinishEntry(index);
}

template <typename Container>
Result<Container> ZipReader::Impl::ReadWhole(std::size_t index)
{
    struct MemoryTarget
    {
        std::byte* m_next;

        [[nodiscard]] Span<std::byte> Next(std::uint64_t remaining) const noexcept
        {
            return {m_next, static_cast<std::size_t>(remaining)};
        }

        [[nodiscard]] Result<void> Commit(Span<const std::byte> chunk) noexcept
        {
            m_next += chunk.size();
            return Success();
        }
    };

    const auto& entry = m_entries[index];
    // The declared size is untrusted, so check it before allocating.
    if (auto checked = CheckEntry(index); !checked)
    {
        return Failure(checked.error());
    }
    Container content;
    if (entry.uncompressedSize > content.max_size())
    {
        return Failure(std::errc::value_too_large);
    }
    content.resize(static_cast<std::size_t>(entry.uncompressedSize));
    if (auto read = Decompress(index, MemoryTarget{reinterpret_cast<std::byte*>(content.data())});
        !read)
    {
        return Failure(read.error());
    }
    return Success(std::move(content));
}

template <typename Sink>
Result<void> ZipReader::Impl::StreamEntry(std::size_t index, const Sink& sink)
{
    struct BufferedTarget
    {
        const Sink& m_sink;
        std::vector<std::byte>& m_buffer;

        [[nodiscard]] Span<std::byte> Next(std::uint64_t) const noexcept { return m_buffer; }

        [[nodiscard]] Result<void> Commit(Span<const std::byte> chunk)
        {
            return m_sink(chunk);
        }
    };

    // Translate allocation failures without catching exceptions from user callbacks.
    auto prepared = Guarded(
        [&]() -> Result<void>
        {
            EnsureTransferBuffer(m_buffer, m_entries[index].uncompressedSize);
            return Success();
        });
    if (!prepared)
    {
        return Failure(prepared.error().code);
    }
    return Decompress(index, BufferedTarget{sink, m_buffer});
}

Result<void> ZipReader::Impl::CheckExtractableEntry(
    std::size_t index, const ZipExtractOptions& options) const noexcept
{
    const auto& entry = m_entries[index];
    if (entry.isSymlink && !options.extractSymlinksAsFiles)
    {
        return Failure(make_error_code(ZipErrc::Unsupported));
    }
    if (entry.isDirectory)
    {
        return Failure(std::errc::is_a_directory);
    }
    return CheckEntry(index);
}

// The caller has already checked the entry, individually or during ExtractAll preflight.
Result<void> ZipReader::Impl::ExtractToFile(
    std::size_t index, const FilePath& path, const ZipExtractOptions& options)
{
    const auto& entry = m_entries[index];
    // Check the path itself rather than rely on exclusive creation: Windows follows a link
    // whose target is missing and would create the file there.
    if (!IsValidPath(path))
    {
        return Failure(std::errc::invalid_argument);
    }
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (status.type() == FileType::none)
    {
        return Failure(error);
    }
    const bool replacing = status.type() != FileType::not_found;
    if (replacing)
    {
        if (!options.overwrite)
        {
            return Failure(std::errc::file_exists);
        }
        if (status.type() == FileType::directory)
        {
            return Failure(std::errc::is_a_directory);
        }
    }

    File file;
    // Use normal extraction permissions for the staged file, including the POSIX umask.
    const auto create = [&](const FilePath& output)
    { return file.Open(output, FileAccess::Write, FileOpenDisposition::CreateNew); };
    auto opened = replacing ? detail::CreateUniqueTemporary(path.parent_path(), create)
                            : create(path);
    if (!opened)
    {
        return opened;
    }
    struct Cleanup
    {
        File* m_file;

        ~Cleanup() noexcept
        {
            if (m_file)
            {
                static_cast<void>(m_file->Close());
                std::error_code ignored;
                std::filesystem::remove(m_file->Path(), ignored);
            }
        }
    } cleanup{&file};
    const auto write = [&](Span<const std::byte> chunk) { return file.Write(chunk); };
    if (auto extracted = StreamEntry(index, write); !extracted)
    {
        return extracted;
    }
    if (auto closed = file.Close(); !closed)
    {
        return closed;
    }
    if (replacing)
    {
        os::replace(file.Path(), path);
    }
    cleanup.m_file = nullptr;

    // Metadata is best effort.
    if (options.restoreModifiedTime)
    {
        std::filesystem::last_write_time(path, entry.modifiedTime, error);
    }
#if !defined(RAD_OS_WINDOWS)
    // A link's mode describes the link, not the file that stands in for it.
    if (m_records[index].isExecutable && !entry.isSymlink)
    {
        // Mirror the read bits, which already reflect the umask.
        using std::filesystem::perms;
        const auto current = std::filesystem::status(path, error).permissions();
        const auto mirror = [current](perms read, perms execute)
        { return (current & read) != perms::none ? execute : perms::none; };
        const auto executable = mirror(perms::owner_read, perms::owner_exec) |
                                mirror(perms::group_read, perms::group_exec) |
                                mirror(perms::others_read, perms::others_exec);
        if (!error)
        {
            std::filesystem::permissions(
                path, executable, std::filesystem::perm_options::add, error);
        }
    }
#endif
    return Success();
}

ZipResult<void> ZipReader::Impl::ExtractAll(const FilePath& root, const ZipExtractOptions& options)
{
    if (!IsValidPath(root))
    {
        return ZipFailure(std::errc::invalid_argument, {}, root);
    }

    // Validate the whole archive before touching the destination.
    std::uint64_t totalSize = 0;
    for (const auto& entry : m_entries)
    {
        if (!options.sanitizeEntryNames &&
            !detail::IsSafeZipEntryName(entry.name, UseWindowsNameRules))
        {
            return ZipFailure(ZipErrc::UnsafeEntryName, entry.name, root);
        }
        if (entry.isDirectory)
        {
            continue;
        }
        if (auto checked = CheckExtractableEntry(entry.index, options); !checked)
        {
            return ZipFailure(checked.error(), entry.name, root);
        }
        if (entry.uncompressedSize > m_limits.maxTotalSize - totalSize)
        {
            return ZipFailure(ZipErrc::LimitExceeded, entry.name, root);
        }
        totalSize += entry.uncompressedSize;
    }

    std::error_code error;
    std::filesystem::create_directories(root, error);
    if (error)
    {
        return ZipFailure(error, {}, root);
    }

    DirectorySet ensured;
    for (const auto& entry : m_entries)
    {
        // The destination path, without the '/' that marks a directory.
        std::string sanitized;
        std::string_view name = entry.name;
        if (options.sanitizeEntryNames)
        {
            sanitized = detail::SanitizeZipEntryName(name, UseWindowsNameRules);
            name = sanitized;
            if (name.empty())
            {
                continue;
            }
        }
        else if (entry.isDirectory)
        {
            name.remove_suffix(1);
        }
        if (entry.isDirectory)
        {
            if (auto created = EnsureDirectories(root, name, ensured, entry.name); !created)
            {
                return created;
            }
            continue;
        }
        if (const auto separator = name.rfind('/'); separator != std::string_view::npos)
        {
            if (auto created =
                    EnsureDirectories(root, name.substr(0, separator), ensured, entry.name);
                !created)
            {
                return created;
            }
        }
        const auto path = root / MakeFilePath(name);
        auto extracted = Guarded(
            [&] { return ExtractToFile(entry.index, path, options); }, entry.name, path);
        if (!extracted)
        {
            return extracted;
        }
    }
    return Success();
}

ZipReader::ZipReader() noexcept = default;
ZipReader::~ZipReader() noexcept = default;
ZipReader::ZipReader(ZipReader&& other) noexcept = default;
ZipReader& ZipReader::operator=(ZipReader&& other) noexcept = default;

ZipResult<void> ZipReader::Open(const FilePath& path, const ZipLimits& limits) noexcept
{
    return Guarded(
        [&]() -> ZipResult<void>
        {
            auto impl = std::make_unique<Impl>(limits);
            if (auto loaded = impl->LoadFile(path, FileAccess::Read); !loaded)
            {
                return loaded;
            }
            m_impl = std::move(impl);
            return Success();
        },
        {}, path);
}

ZipResult<void> ZipReader::OpenMemory(
    Span<const std::byte> archive, const ZipLimits& limits) noexcept
{
    return Guarded(
        [&]() -> ZipResult<void>
        {
            auto impl = std::make_unique<Impl>(limits);
            impl->m_stream.Attach(archive);
            if (auto loaded = impl->Load(); !loaded)
            {
                return loaded;
            }
            m_impl = std::move(impl);
            return Success();
        });
}

void ZipReader::Close() noexcept
{
    m_impl.reset();
}

bool ZipReader::IsOpen() const noexcept
{
    return m_impl != nullptr;
}

Span<const ZipEntry> ZipReader::Entries() const noexcept
{
    return m_impl ? Span<const ZipEntry>(m_impl->m_entries) : Span<const ZipEntry>();
}

const ZipEntry* ZipReader::Find(std::string_view name) const noexcept
{
    if (!m_impl)
    {
        return nullptr;
    }
    const auto found = m_impl->m_index.find(name);
    return found != m_impl->m_index.end() ? &m_impl->m_entries[found->second] : nullptr;
}

ZipResult<const ZipEntry*> ZipReader::RequireEntry(
    std::string_view name, const FilePath* destination) const noexcept
{
    if (const auto* entry = Find(name))
    {
        return Success(entry);
    }
    if (!m_impl)
    {
        return destination ? ZipFailure(std::errc::bad_file_descriptor, name, *destination)
                           : ZipFailure(std::errc::bad_file_descriptor, name);
    }
    return ZipFailure(
        ZipErrc::EntryNotFound, name, destination ? *destination : m_impl->m_stream.Path());
}

ZipResult<std::vector<std::byte>> ZipReader::ReadBytes(const ZipEntry& entry) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entry.name);
    }
    return Guarded(
        [&]() -> Result<std::vector<std::byte>>
        {
            const auto index = m_impl->Locate(entry);
            if (!index)
            {
                return Failure(index.error());
            }
            return m_impl->ReadWhole<std::vector<std::byte>>(index.value());
        },
        entry.name, m_impl->m_stream.Path());
}

ZipResult<std::vector<std::byte>> ZipReader::ReadBytes(std::string_view name) noexcept
{
    auto entry = RequireEntry(name);
    if (!entry)
    {
        return Failure(std::move(entry).error());
    }
    return ReadBytes(*entry.value());
}

ZipResult<std::string> ZipReader::ReadText(const ZipEntry& entry) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entry.name);
    }
    return Guarded(
        [&]() -> Result<std::string>
        {
            const auto index = m_impl->Locate(entry);
            if (!index)
            {
                return Failure(index.error());
            }
            return m_impl->ReadWhole<std::string>(index.value());
        },
        entry.name, m_impl->m_stream.Path());
}

ZipResult<std::string> ZipReader::ReadText(std::string_view name) noexcept
{
    auto entry = RequireEntry(name);
    if (!entry)
    {
        return Failure(std::move(entry).error());
    }
    return ReadText(*entry.value());
}

ZipResult<void> ZipReader::ReadChunks(const ZipEntry& entry, const ChunkCallback& callback)
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entry.name);
    }
    if (!callback)
    {
        return ZipFailure(std::errc::invalid_argument, entry.name, m_impl->m_stream.Path());
    }
    const auto index = m_impl->Locate(entry);
    if (!index)
    {
        return ZipFailure(index.error(), entry.name, m_impl->m_stream.Path());
    }
    return WithContext(
        m_impl->StreamEntry(index.value(), callback), entry.name, m_impl->m_stream.Path());
}

ZipResult<void> ZipReader::ReadChunks(std::string_view name, const ChunkCallback& callback)
{
    auto entry = RequireEntry(name);
    if (!entry)
    {
        return Failure(std::move(entry).error());
    }
    return ReadChunks(*entry.value(), callback);
}

ZipResult<void> ZipReader::Verify() noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor);
    }
    auto remaining = m_impl->m_limits.maxTotalSize;
    for (const auto& entry : Entries())
    {
        if (entry.uncompressedSize > remaining)
        {
            return ZipFailure(ZipErrc::LimitExceeded, entry.name, m_impl->m_stream.Path());
        }
        remaining -= entry.uncompressedSize;
        if (auto verified = Verify(entry); !verified)
        {
            return verified;
        }
    }
    return Success();
}

ZipResult<void> ZipReader::Verify(const ZipEntry& entry) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entry.name);
    }
    const auto index = m_impl->Locate(entry);
    if (!index)
    {
        return ZipFailure(index.error(), entry.name, m_impl->m_stream.Path());
    }
    return WithContext(
        m_impl->StreamEntry(index.value(), [](Span<const std::byte>) { return Success(); }),
        entry.name, m_impl->m_stream.Path());
}

ZipResult<void> ZipReader::ExtractFile(
    const ZipEntry& entry, const FilePath& destinationFile,
    const ZipExtractOptions& options) noexcept
{
    return Guarded(
        [&]() -> Result<void>
        {
            if (!m_impl)
            {
                return Failure(std::errc::bad_file_descriptor);
            }
            const auto index = m_impl->Locate(entry);
            if (!index)
            {
                return Failure(index.error());
            }
            if (auto checked = m_impl->CheckExtractableEntry(index.value(), options); !checked)
            {
                return checked;
            }
            return m_impl->ExtractToFile(index.value(), destinationFile, options);
        },
        entry.name, destinationFile);
}

ZipResult<void> ZipReader::ExtractFile(
    std::string_view name, const FilePath& destinationFile,
    const ZipExtractOptions& options) noexcept
{
    auto entry = RequireEntry(name, &destinationFile);
    if (!entry)
    {
        return Failure(std::move(entry).error());
    }
    return ExtractFile(*entry.value(), destinationFile, options);
}

ZipResult<void> ZipReader::ExtractAll(
    const FilePath& destinationDirectory, const ZipExtractOptions& options) noexcept
{
    return Guarded(
        [&]() -> ZipResult<void>
        {
            if (!m_impl)
            {
                return ZipFailure(std::errc::bad_file_descriptor, {}, destinationDirectory);
            }
            return m_impl->ExtractAll(destinationDirectory, options);
        },
        {}, destinationDirectory);
}

////////////////////////////////////////////////////////////////////////////////
// ZipWriter
////////////////////////////////////////////////////////////////////////////////

struct ZipWriter::Impl
{
    explicit Impl(ZipWriteMode mode = ZipWriteMode::Update) : m_mode(mode), m_entries(mode) {}

    struct SourceItem
    {
        std::string name;
        FilePath path;
        bool isDirectory = false;
    };

    struct SourceLevel
    {
        std::string prefix; // Empty, or an entry name ending with '/'.
        std::vector<SourceItem> items;
        std::size_t next = 0;
    };

    ~Impl() noexcept { Discard(); }

    void Discard() noexcept;
    [[nodiscard]] ZipResult<void> LoadOriginal();
    [[nodiscard]] Result<void> OpenOutput(const FilePath& destination);
    [[nodiscard]] Result<void> OpenAppend();
    [[nodiscard]] Result<void> OpenStream(std::int32_t flags);
    [[nodiscard]] Result<void> FinishOutput();
    [[nodiscard]] ZipResult<void> CopyEntries(Impl& output, ZipReader& staged);
    [[nodiscard]] Result<void> CopyEntry(ZipReader::Impl& source, const ZipEntry& entry);
    [[nodiscard]] ZipResult<void> Commit();

    // A failed modification invalidates the archive.
    template <typename Operation>
    [[nodiscard]] ZipResult<void> Run(
        std::string_view name, Operation&& operation, const FilePath& path = {},
        bool edit = false) noexcept
    {
        if (m_error)
        {
            return ZipFailure(m_error->code, m_error->entryName, m_error->path);
        }
        const auto& contextPath = path.empty() ? m_destination : path;
        if (edit && m_mode == ZipWriteMode::Append)
        {
            m_error = MakeZipError(
                std::make_error_code(std::errc::operation_not_supported), name, contextPath);
            return ZipFailure(m_error->code, name, contextPath);
        }
        auto result = Guarded(std::forward<Operation>(operation), name, contextPath);
        if (!result)
        {
            const auto& error = result.error();
            m_error = MakeZipError(error.code, error.entryName, error.path);
        }
        return result;
    }

    template <typename Operation>
    [[nodiscard]] ZipResult<void> RunEdit(
        std::string_view name, Operation&& operation, const FilePath& path = {}) noexcept
    {
        return Run(name, std::forward<Operation>(operation), path, /*edit=*/true);
    }

    [[nodiscard]] Result<void> BeginEntry(
        const std::string& storedName, bool isDirectory, std::uint64_t size,
        std::int64_t modifiedUnixTime, std::uint32_t permissions);
    [[nodiscard]] Result<void> WriteData(Span<const std::byte> data) noexcept;
    [[nodiscard]] Result<void> EndEntry() noexcept;

    [[nodiscard]] Result<void> AddBytes(
        std::string_view name, Span<const std::byte> content, bool replace = false);
    [[nodiscard]] Result<void> AddFile(
        std::string_view name, const FilePath& source, bool replace = false);
    [[nodiscard]] Result<void> AddDirectoryEntry(std::string_view name);
    [[nodiscard]] ZipResult<void> AddDirectory(
        std::string_view entryPrefix, const FilePath& source, bool replace);
    [[nodiscard]] ZipResult<SourceLevel> ListSource(const FilePath& directory, std::string prefix);
    [[nodiscard]] bool IsOwnArchive(const FilePath& path) const;

    detail::ZipStream m_stream;
    void* m_zipHandle = nullptr;
    FilePath m_destination;
    FilePath m_temporary; // Empty once committed or removed.
    ZipWriteMode m_mode;
    ZipWriteOptions m_options;
    std::optional<ZipError> m_error;
    detail::ZipEntryTable m_entries;
    ZipReader m_original;
    std::vector<std::byte> m_buffer;
    std::uint64_t m_centralDirectorySize = 0;
}; // struct ZipWriter::Impl

void ZipWriter::Impl::Discard() noexcept
{
    if (m_zipHandle != nullptr)
    {
        // Closing would write the central directory; fail the stream so that it does not.
        m_stream.Fail(std::make_error_code(std::errc::operation_canceled));
        mz_zip_close(m_zipHandle);
        mz_zip_delete(&m_zipHandle);
    }
    static_cast<void>(m_stream.CloseFile());
    if (!m_temporary.empty())
    {
        std::error_code error;
        std::filesystem::remove(m_temporary, error);
        m_temporary.clear();
    }
}

ZipResult<void> ZipWriter::Impl::LoadOriginal()
{
    const auto access = m_mode == ZipWriteMode::Append ? FileAccess::ReadWrite : FileAccess::Read;
    m_original.m_impl = std::make_unique<ZipReader::Impl>();
    if (auto opened = m_original.m_impl->LoadFile(m_destination, access); !opened)
    {
        return opened;
    }
    return m_entries.Load(m_original.Entries());
}

Result<void> ZipWriter::Impl::OpenOutput(const FilePath& destination)
{
    auto temporary = File::CreateTemporary(destination.parent_path());
    if (!temporary)
    {
        return Failure(temporary.error());
    }
    m_temporary = temporary.value().Path();
    m_stream.Attach(std::move(temporary.value()), 0);
    return OpenStream(MZ_OPEN_MODE_WRITE);
}

Result<void> ZipWriter::Impl::OpenAppend()
{
    // minizip-ng copies the existing directory into a 32-bit memory stream. Bound
    // the whole tail before opening it and check that only entry records were copied.
    auto& original = *m_original.m_impl;
    const auto size = original.m_stream.Size();
    const auto start =
        original.m_records.empty()
            ? 0
            : static_cast<std::uint64_t>(original.m_records.front().directoryPosition);
    if (size - start > MaximumCentralDirectorySize)
    {
        return Failure(make_error_code(ZipErrc::LimitExceeded));
    }
    if (!original.m_records.empty())
    {
        m_centralDirectorySize = original.m_stream.Position() - start;
    }
    m_stream.Attach(original.m_stream.DetachFile(), size);
    m_original.Close();
    if (auto opened = OpenStream(MZ_OPEN_MODE_READWRITE | MZ_OPEN_MODE_APPEND); !opened)
    {
        return opened;
    }
    void* directory = nullptr;
    if (mz_zip_get_cd_mem_stream(m_zipHandle, &directory) != MZ_OK ||
        mz_stream_tell(directory) != static_cast<std::int64_t>(m_centralDirectorySize))
    {
        return Failure(make_error_code(ZipErrc::InvalidArchive));
    }
    return Success();
}

Result<void> ZipWriter::Impl::OpenStream(std::int32_t flags)
{
    m_zipHandle = mz_zip_create();
    if (m_zipHandle == nullptr)
    {
        return Failure(std::errc::not_enough_memory);
    }
    mz_zip_set_data_descriptor(m_zipHandle, 0);
    mz_zip_set_version_madeby(m_zipHandle, VersionMadeBy);
    const auto status = mz_zip_open(m_zipHandle, m_stream.Handle(), flags);
    if (status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    return Success();
}

Result<void> ZipWriter::Impl::FinishOutput()
{
    const auto status = mz_zip_close(m_zipHandle);
    mz_zip_delete(&m_zipHandle);
    if (status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    return m_stream.CloseFile();
}

Result<void> ZipWriter::Impl::CopyEntry(ZipReader::Impl& source, const ZipEntry& entry)
{
    if (auto checked = source.CheckEntry(entry.index); !checked)
    {
        return checked;
    }
    auto* input = source.m_zipHandle;
    auto status = mz_zip_goto_entry(input, source.m_records[entry.index].directoryPosition);
    mz_zip_file* info = nullptr;
    if (status == MZ_OK)
    {
        status = mz_zip_entry_get_info(input, &info);
    }
    if (status == MZ_OK)
    {
        status = mz_zip_entry_read_open(input, 1, nullptr);
    }
    if (status != MZ_OK || source.m_stream.Error())
    {
        return Failure(ReadError(source.m_stream, status));
    }
    m_centralDirectorySize +=
        CentralHeaderSize + info->filename_size + info->extrafield_size + info->comment_size + 32;
    if (m_centralDirectorySize > MaximumCentralDirectorySize)
    {
        return Failure(make_error_code(ZipErrc::LimitExceeded));
    }
    // minizip-ng writes comments as C strings and forces Store for directory attributes.
    // Refuse records that would get a different size or compression method in the header.
    if (std::string_view(info->comment, info->comment_size).find('\0') != std::string_view::npos ||
        (entry.compression != ZipCompression::Store &&
         mz_zip_attrib_is_dir(info->external_fa, info->version_madeby) == MZ_OK))
    {
        return Failure(make_error_code(ZipErrc::Unsupported));
    }
    auto header = *info;
    if (entry.uncompressedSize == 0 && entry.compressedSize < UINT32_MAX &&
        m_stream.Position() < UINT32_MAX)
    {
        header.zip64 = MZ_ZIP64_DISABLE;
    }
    // A zero level forces Store even in raw mode. Keep the original compression method.
    status = mz_zip_entry_write_open(m_zipHandle, &header, -1, 1, nullptr);
    if (status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    EnsureTransferBuffer(m_buffer, entry.compressedSize);
    auto remaining = entry.compressedSize;
    while (remaining > 0)
    {
        const auto count =
            static_cast<std::int32_t>(std::min<std::uint64_t>(remaining, m_buffer.size()));
        const auto read = mz_zip_entry_read(input, m_buffer.data(), count);
        if (read <= 0 || source.m_stream.Error())
        {
            return Failure(ReadError(source.m_stream, read));
        }
        if (auto written =
                WriteData(Span<const std::byte>(m_buffer).first(static_cast<std::size_t>(read)));
            !written)
        {
            return written;
        }
        remaining -= static_cast<std::uint64_t>(read);
    }
    status = mz_zip_entry_close(input);
    if (status != MZ_OK || source.m_stream.Error())
    {
        return Failure(ReadError(source.m_stream, status));
    }
    status = mz_zip_entry_close_raw(
        m_zipHandle, static_cast<std::int64_t>(entry.uncompressedSize), entry.crc32);
    if (status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    return Success();
}

ZipResult<void> ZipWriter::Impl::CopyEntries(Impl& output, ZipReader& staged)
{
    const auto originalCount = m_original.Entries().size();
    for (const auto record : m_entries.Order())
    {
        if (record == detail::ZipEntryTable::Removed)
        {
            continue;
        }
        auto& reader = record < originalCount ? m_original : staged;
        const auto index = record < originalCount ? record : record - originalCount;
        if (index >= reader.Entries().size())
        {
            return ZipFailure(ZipErrc::InvalidArchive, {}, m_destination);
        }
        const auto& entry = reader.Entries()[index];
        auto copied = Guarded(
            [&] { return output.CopyEntry(*reader.m_impl, entry); }, entry.name, m_destination);
        if (!copied)
        {
            return copied;
        }
    }
    return Success();
}

ZipResult<void> ZipWriter::Impl::Commit()
{
    if (m_error)
    {
        return Failure(std::move(*m_error));
    }
    if (m_mode == ZipWriteMode::Append && m_temporary.empty())
    {
        if (!m_entries.Changed())
        {
            return Success();
        }
        if (auto finished = FinishOutput(); !finished)
        {
            return ZipFailure(finished.error(), {}, m_destination);
        }
        // Do not leave a stale end record if the original archive had trailing data.
        if (m_stream.Position() < m_stream.Size())
        {
            std::filesystem::resize_file(m_destination, m_stream.Position());
        }
        return Success();
    }
    if (m_original.IsOpen() && !m_entries.Changed())
    {
        return Success();
    }

    // Pure deletions can copy directly into the empty output. Otherwise merge staged
    // records with the originals in one pass, without recompressing either source.
    const auto originalCount = m_original.Entries().size();
    const bool rebuild = m_entries.NeedsRebuild();
    Impl compact;
    ZipReader staged;
    auto& output = rebuild ? compact : *this;
    if (rebuild)
    {
        if (auto finished = FinishOutput(); !finished)
        {
            return ZipFailure(finished.error(), {}, m_destination);
        }
        if (auto opened = staged.Open(m_temporary); !opened)
        {
            return opened;
        }
        if (auto opened = compact.OpenOutput(m_destination); !opened)
        {
            return ZipFailure(opened.error(), {}, m_destination);
        }
    }
    if (m_original.IsOpen())
    {
        const char* comment = nullptr;
        if (mz_zip_get_comment(m_original.m_impl->m_zipHandle, &comment) == MZ_OK)
        {
            const auto status = mz_zip_set_comment(output.m_zipHandle, comment);
            if (status != MZ_OK)
            {
                return ZipFailure(WriteError(output.m_stream, status), {}, m_destination);
            }
        }
    }
    if (rebuild || originalCount != 0)
    {
        if (auto copied = CopyEntries(output, staged); !copied)
        {
            return copied;
        }
    }
    m_original.Close();
    if (auto closed = output.FinishOutput(); !closed)
    {
        return ZipFailure(closed.error(), {}, m_destination);
    }
    os::replace(output.m_temporary, m_destination);
    output.m_temporary.clear();
    return Success();
}

Result<void> ZipWriter::Impl::BeginEntry(
    const std::string& storedName, bool isDirectory, std::uint64_t size,
    std::int64_t modifiedUnixTime, [[maybe_unused]] std::uint32_t permissions)
{
    // Name, extended timestamp, and a possible Zip64 field.
    m_centralDirectorySize += CentralHeaderSize + storedName.size() + 9 + 32;
    if (m_centralDirectorySize > MaximumCentralDirectorySize)
    {
        return Failure(make_error_code(ZipErrc::LimitExceeded));
    }

    const bool store = isDirectory || size == 0 || m_options.compression == ZipCompression::Store;
    mz_zip_file info{};
    info.version_madeby = VersionMadeBy;
    info.flag = MZ_ZIP_FLAG_UTF8;
    info.compression_method =
        static_cast<std::uint16_t>(store ? MZ_COMPRESS_METHOD_STORE : MZ_COMPRESS_METHOD_DEFLATE);
    // The DOS timestamp is clamped to its range; the extended timestamp keeps the exact time.
    info.modified_date =
        static_cast<time_t>(std::clamp(modifiedUnixTime, MinimumDosUnixTime, MaximumDosUnixTime));
    info.uncompressed_size = static_cast<std::int64_t>(size);
    info.filename = storedName.c_str();
#if defined(RAD_OS_WINDOWS)
    info.external_fa = isDirectory ? 0x10 : 0x20;
#else
    info.external_fa =
        isDirectory ? ((0040000U | permissions) << 16) | 0x10 : (0100000U | permissions) << 16;
#endif
    // minizip-ng treats a size of zero as unknown and reserves a Zip64 field for it.
    info.zip64 = static_cast<std::uint16_t>(
        size == 0 && m_stream.Position() < UINT32_MAX ? MZ_ZIP64_DISABLE : MZ_ZIP64_AUTO);

    std::array<std::uint8_t, 9> extendedTimestamp{};
    if (modifiedUnixTime >= 0 && modifiedUnixTime <= INT32_MAX)
    {
        const auto seconds = static_cast<std::uint32_t>(modifiedUnixTime);
        extendedTimestamp = {
            ExtendedTimestampId & 0xFF,
            ExtendedTimestampId >> 8,
            5,
            0,
            1, // Modification time only.
            static_cast<std::uint8_t>(seconds),
            static_cast<std::uint8_t>(seconds >> 8),
            static_cast<std::uint8_t>(seconds >> 16),
            static_cast<std::uint8_t>(seconds >> 24),
        };
        info.extrafield = extendedTimestamp.data();
        info.extrafield_size = static_cast<std::uint16_t>(extendedTimestamp.size());
    }

    const auto level = static_cast<std::int16_t>(store ? 0 : m_options.level);
    if (const auto status = mz_zip_entry_write_open(m_zipHandle, &info, level, 0, nullptr);
        status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    return Success();
}

Result<void> ZipWriter::Impl::WriteData(Span<const std::byte> data) noexcept
{
    while (!data.empty())
    {
        const auto count = static_cast<std::int32_t>(std::min(data.size(), MaximumTransferSize));
        const auto written = mz_zip_entry_write(m_zipHandle, data.data(), count);
        if (written != count || m_stream.Error())
        {
            return Failure(WriteError(m_stream, written));
        }
        data = data.subspan(static_cast<std::size_t>(count));
    }
    return Success();
}

Result<void> ZipWriter::Impl::EndEntry() noexcept
{
    // minizip-ng ignores a failure to flush the end of the entry; the stream remembers it.
    if (const auto status = mz_zip_entry_close(m_zipHandle); status != MZ_OK || m_stream.Error())
    {
        return Failure(WriteError(m_stream, status));
    }
    return Success();
}

Result<void> ZipWriter::Impl::AddBytes(
    std::string_view name, Span<const std::byte> content, bool replace)
{
    if (auto valid = detail::ZipEntryTable::ValidateName(name, /*isDirectory=*/false); !valid)
    {
        return valid;
    }
    if (const auto reserved = m_entries.Reserve(name, /*isDirectory=*/false, replace); !reserved)
    {
        return Failure(reserved.error());
    }
    if (auto begun = BeginEntry(std::string(name), false, content.size(), std::time(nullptr), 0644);
        !begun)
    {
        return begun;
    }
    if (auto written = WriteData(content); !written)
    {
        return written;
    }
    return EndEntry();
}

Result<void> ZipWriter::Impl::AddFile(std::string_view name, const FilePath& source, bool replace)
{
    if (auto valid = detail::ZipEntryTable::ValidateName(name, /*isDirectory=*/false); !valid)
    {
        return valid;
    }
    File file;
    if (auto opened = file.Open(source, FileAccess::Read); !opened)
    {
        return opened;
    }
    const auto size = file.Size();
    if (!size)
    {
        return Failure(size.error());
    }
    std::error_code error;
    const auto modifiedTime = std::filesystem::last_write_time(source, error);
    if (error)
    {
        return Failure(error);
    }
    std::uint32_t permissions = 0644;
#if !defined(RAD_OS_WINDOWS)
    const auto status = std::filesystem::status(source, error);
    if (error)
    {
        return Failure(error);
    }
    permissions = static_cast<std::uint32_t>(status.permissions()) & 0777;
#endif

    if (const auto reserved = m_entries.Reserve(name, /*isDirectory=*/false, replace); !reserved)
    {
        return Failure(reserved.error());
    }
    if (auto begun = BeginEntry(
            std::string(name), false, size.value(), ToUnixTime(modifiedTime), permissions);
        !begun)
    {
        return begun;
    }
    // The header fixes whether the entry is Zip64, so never write more than the size it
    // was given.
    EnsureTransferBuffer(m_buffer, size.value());
    auto remaining = size.value();
    while (remaining > 0)
    {
        const auto request =
            static_cast<std::size_t>(std::min<std::uint64_t>(remaining, m_buffer.size()));
        const auto read = file.Read(Span<std::byte>(m_buffer).first(request));
        if (!read)
        {
            return Failure(read.error());
        }
        if (read.value() == 0)
        {
            return Failure(std::errc::io_error);
        }
        if (auto written = WriteData(Span<const std::byte>(m_buffer).first(read.value())); !written)
        {
            return written;
        }
        remaining -= read.value();
    }
    return EndEntry();
}

Result<void> ZipWriter::Impl::AddDirectoryEntry(std::string_view name)
{
    if (auto valid = detail::ZipEntryTable::ValidateName(name, /*isDirectory=*/true); !valid)
    {
        return valid;
    }
    const auto reserved = m_entries.Reserve(name, /*isDirectory=*/true);
    if (!reserved)
    {
        return Failure(reserved.error());
    }
    if (!reserved.value())
    {
        return Success();
    }
    if (auto begun = BeginEntry(std::string(name) + '/', true, 0, std::time(nullptr), 0755); !begun)
    {
        return begun;
    }
    return EndEntry();
}

bool ZipWriter::Impl::IsOwnArchive(const FilePath& path) const
{
    const auto name = path.filename();
    if (name != m_temporary.filename() && name != m_destination.filename())
    {
        return false;
    }
    std::error_code error;
    return (!m_temporary.empty() && std::filesystem::equivalent(path, m_temporary, error)) ||
           std::filesystem::equivalent(path, m_destination, error);
}

ZipResult<ZipWriter::Impl::SourceLevel> ZipWriter::Impl::ListSource(
    const FilePath& directory, std::string prefix)
{
    SourceLevel level;
    level.prefix = std::move(prefix);
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end;
         it.increment(error))
    {
        // Only real directories are descended into; everything else is followed.
        const auto linkStatus = it->symlink_status(error);
        if (error)
        {
            return ZipFailure(error, level.prefix, it->path());
        }
        const bool isDirectory = std::filesystem::is_directory(linkStatus);
        if (!isDirectory)
        {
            const auto status = it->status(error);
            if (status.type() == FileType::none)
            {
                return ZipFailure(error, level.prefix, it->path());
            }
            error.clear();
            if (!std::filesystem::is_regular_file(status) || IsOwnArchive(it->path()))
            {
                continue;
            }
        }
        auto name = NameToUtf8(it->path().filename());
        if (!name)
        {
            return ZipFailure(name.error(), level.prefix, it->path());
        }
        level.items.push_back({std::move(name.value()), it->path(), isDirectory});
    }
    if (error)
    {
        return ZipFailure(error, level.prefix, directory);
    }
    std::ranges::sort(level.items, {}, &SourceItem::name);
    return Success(std::move(level));
}

ZipResult<void> ZipWriter::Impl::AddDirectory(
    std::string_view entryPrefix, const FilePath& source, bool replace)
{
    std::string prefix(entryPrefix);
    if (prefix.ends_with('/'))
    {
        prefix.pop_back();
    }
    if (!entryPrefix.empty())
    {
        if (auto added = AddDirectoryEntry(prefix); !added)
        {
            return ZipFailure(added.error(), entryPrefix, source);
        }
        prefix.push_back('/');
    }

    std::vector<SourceLevel> levels;
    {
        auto root = ListSource(source, std::move(prefix));
        if (!root)
        {
            return Failure(std::move(root).error());
        }
        levels.push_back(std::move(root.value()));
    }
    while (!levels.empty())
    {
        auto& level = levels.back();
        if (level.next == level.items.size())
        {
            levels.pop_back();
            continue;
        }
        const auto& item = level.items[level.next++];
        auto name = level.prefix + item.name;
        if (!item.isDirectory)
        {
            if (auto added = AddFile(name, item.path, replace); !added)
            {
                return ZipFailure(added.error(), name, item.path);
            }
            continue;
        }
        if (auto added = AddDirectoryEntry(name); !added)
        {
            return ZipFailure(added.error(), name, item.path);
        }
        name.push_back('/');
        auto children = ListSource(item.path, std::move(name));
        if (!children)
        {
            return Failure(std::move(children).error());
        }
        levels.push_back(std::move(children.value()));
    }
    return Success();
}

ZipWriter::ZipWriter() noexcept = default;
ZipWriter::~ZipWriter() noexcept = default;
ZipWriter::ZipWriter(ZipWriter&& other) noexcept = default;
ZipWriter& ZipWriter::operator=(ZipWriter&& other) noexcept = default;

ZipResult<void> ZipWriter::Open(
    const FilePath& path, ZipWriteMode mode, const ZipWriteOptions& options) noexcept
{
    return Guarded(
        [&]() -> ZipResult<void>
        {
            const bool validOptions = (options.compression == ZipCompression::Store ||
                                       options.compression == ZipCompression::Deflate) &&
                                      options.level >= 1 && options.level <= 9;
            const bool validMode = mode == ZipWriteMode::Update || mode == ZipWriteMode::Create ||
                                   mode == ZipWriteMode::Append;
            if (!validMode || !validOptions || !IsValidPath(path) || !path.has_filename())
            {
                return ZipFailure(std::errc::invalid_argument, {}, path);
            }
            std::error_code error;
            auto destination = std::filesystem::absolute(path, error);
            if (error)
            {
                return ZipFailure(error, {}, path);
            }
#if defined(RAD_OS_WINDOWS)
            // A colon would address an alternate data stream.
            if (destination.filename().native().find(L':') != FilePath::string_type::npos)
            {
                return ZipFailure(std::errc::invalid_argument, {}, path);
            }
#endif
            const auto status = std::filesystem::symlink_status(destination, error);
            if (status.type() == FileType::none)
            {
                return ZipFailure(error, {}, path);
            }
            if (status.type() != FileType::not_found && status.type() != FileType::regular)
            {
                return ZipFailure(
                    status.type() == FileType::directory ? std::errc::is_a_directory
                                                         : std::errc::invalid_argument,
                    {}, path);
            }

            auto impl = std::make_unique<Impl>(mode);
            impl->m_destination = std::move(destination);
            impl->m_options = options;
            const bool existing = status.type() == FileType::regular;
            if (mode != ZipWriteMode::Create && existing)
            {
                if (auto loaded = impl->LoadOriginal(); !loaded)
                {
                    return ZipFailure(loaded.error().code, loaded.error().entryName, path);
                }
            }
            const auto opened = mode == ZipWriteMode::Append && existing
                                    ? impl->OpenAppend()
                                    : impl->OpenOutput(impl->m_destination);
            if (!opened)
            {
                return ZipFailure(opened.error(), {}, path);
            }
            m_impl = std::move(impl);
            return Success();
        },
        {}, path);
}

ZipResult<void> ZipWriter::Close() noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor);
    }
    // Destroying the Impl discards whatever Commit did not finish.
    const auto impl = std::move(m_impl);
    return Guarded([&] { return impl->Commit(); }, {}, impl->m_destination);
}

bool ZipWriter::IsOpen() const noexcept
{
    return m_impl != nullptr;
}

bool ZipWriter::Contains(std::string_view entryName) const noexcept
{
    return m_impl && m_impl->m_entries.Contains(entryName);
}

ZipResult<void> ZipWriter::AddBytes(
    std::string_view entryName, Span<const std::byte> content) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName);
    }
    return m_impl->Run(entryName, [&] { return m_impl->AddBytes(entryName, content); });
}

ZipResult<void> ZipWriter::AddText(std::string_view entryName, std::string_view content) noexcept
{
    return AddBytes(entryName, std::as_bytes(std::span(content)));
}

ZipResult<void> ZipWriter::AddFile(std::string_view entryName, const FilePath& source) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName, source);
    }
    return m_impl->Run(entryName, [&] { return m_impl->AddFile(entryName, source); }, source);
}

ZipResult<void> ZipWriter::AddDirectory(std::string_view entryName) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName);
    }
    if (entryName.ends_with('/'))
    {
        entryName.remove_suffix(1);
    }
    return m_impl->Run(entryName, [&] { return m_impl->AddDirectoryEntry(entryName); });
}

ZipResult<void> ZipWriter::AddDirectory(
    std::string_view entryPrefix, const FilePath& source) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryPrefix, source);
    }
    return m_impl->Run(
        entryPrefix, [&] { return m_impl->AddDirectory(entryPrefix, source, false); }, source);
}

ZipResult<void> ZipWriter::WriteBytes(
    std::string_view entryName, Span<const std::byte> content) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName);
    }
    return m_impl->RunEdit(entryName, [&] { return m_impl->AddBytes(entryName, content, true); });
}

ZipResult<void> ZipWriter::WriteText(std::string_view entryName, std::string_view content) noexcept
{
    return WriteBytes(entryName, std::as_bytes(std::span(content)));
}

ZipResult<void> ZipWriter::WriteFile(std::string_view entryName, const FilePath& source) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName, source);
    }
    return m_impl->RunEdit(
        entryName, [&] { return m_impl->AddFile(entryName, source, true); }, source);
}

ZipResult<void> ZipWriter::WriteDirectory(
    std::string_view entryPrefix, const FilePath& source) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryPrefix, source);
    }
    return m_impl->RunEdit(
        entryPrefix, [&] { return m_impl->AddDirectory(entryPrefix, source, true); }, source);
}

ZipResult<void> ZipWriter::Remove(std::string_view entryName) noexcept
{
    if (!m_impl)
    {
        return ZipFailure(std::errc::bad_file_descriptor, entryName);
    }
    return m_impl->RunEdit(entryName, [&] { return m_impl->m_entries.Remove(entryName); });
}

////////////////////////////////////////////////////////////////////////////////
// Convenience functions
////////////////////////////////////////////////////////////////////////////////

ZipResult<void> CreateZip(
    const FilePath& archive, const FilePath& source, const ZipWriteOptions& options) noexcept
{
    return Guarded(
        [&]() -> ZipResult<void>
        {
            std::error_code error;
            const auto status = std::filesystem::status(source, error);
            if (status.type() == FileType::none || status.type() == FileType::not_found)
            {
                return ZipFailure(
                    error ? error : std::make_error_code(std::errc::no_such_file_or_directory),
                    {}, source);
            }
            ZipWriter writer;
            if (auto opened = writer.Open(archive, ZipWriteMode::Create, options); !opened)
            {
                return opened;
            }
            if (std::filesystem::is_directory(status))
            {
                if (auto added = writer.AddDirectory({}, source); !added)
                {
                    return added;
                }
            }
            else
            {
                const auto name = NameToUtf8(std::filesystem::absolute(source).filename());
                if (!name)
                {
                    return ZipFailure(name.error(), {}, source);
                }
                if (auto added = writer.AddFile(name.value(), source); !added)
                {
                    return added;
                }
            }
            return writer.Close();
        },
        {}, source);
}

ZipResult<void> ExtractZip(
    const FilePath& archive, const FilePath& destinationDirectory,
    const ZipExtractOptions& options) noexcept
{
    ZipReader reader;
    if (auto opened = reader.Open(archive); !opened)
    {
        return opened;
    }
    return reader.ExtractAll(destinationDirectory, options);
}

} // namespace rad
