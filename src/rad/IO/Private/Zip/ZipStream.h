#pragma once

#include <rad/Core/Result.h>
#include <rad/Core/Span.h>
#include <rad/IO/File.h>

#include <mz.h>
#include <mz_strm.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <system_error>

namespace rad::detail
{

// Presents a File or a caller-owned byte range as a seekable minizip-ng stream.
//
// minizip-ng reports only generic status codes and drops some write failures, such as the
// final flush of an entry. The first I/O error is therefore latched here: check Error()
// after each archive operation. Once it is set, all further stream I/O fails.
class ZipStream
{
public:
    ZipStream() noexcept;

    ZipStream(const ZipStream&) = delete;
    ZipStream& operator=(const ZipStream&) = delete;

    // The file may be at any position. size is its current length; pass 0 for a new file.
    void Attach(File file, std::uint64_t size) noexcept;
    // Transfer the validated file to the append stream without reopening its path.
    [[nodiscard]] File DetachFile() noexcept;
    // Read-only. The bytes are not copied.
    void Attach(Span<const std::byte> memory) noexcept;
    // Flushes and closes an attached file, reporting a latched error first.
    [[nodiscard]] Result<void> CloseFile() noexcept;

    // The mz_stream to hand to minizip-ng. Stable for the lifetime of this object.
    [[nodiscard]] void* Handle() noexcept { return &m_bridge; }
    [[nodiscard]] const std::error_code& Error() const noexcept { return m_error; }
    [[nodiscard]] const FilePath& Path() const noexcept { return m_file.Path(); }
    // Latches an error unless one is already set.
    void Fail(std::error_code error) noexcept;

    [[nodiscard]] std::uint64_t Position() const noexcept { return m_position; }
    [[nodiscard]] std::uint64_t Size() const noexcept { return m_size; }

private:
    // minizip-ng requires the mz_stream to be the first member of the stream object.
    struct Bridge
    {
        mz_stream stream;
        ZipStream* owner;
    };

    [[nodiscard]] static ZipStream& Owner(void* stream) noexcept;
    [[nodiscard]] static std::int32_t IsOpenCallback(void* stream);
    [[nodiscard]] static std::int32_t ReadCallback(void* stream, void* buffer, std::int32_t size);
    [[nodiscard]] static std::int32_t WriteCallback(
        void* stream, const void* buffer, std::int32_t size);
    [[nodiscard]] static std::int64_t TellCallback(void* stream);
    [[nodiscard]] static std::int32_t SeekCallback(
        void* stream, std::int64_t offset, std::int32_t origin);
    [[nodiscard]] static std::int32_t CloseCallback(void* stream);
    [[nodiscard]] static std::int32_t ErrorCallback(void* stream);

    // Moves the file to the logical position if it is elsewhere.
    [[nodiscard]] bool SyncFilePosition() noexcept;

    static mz_stream_vtbl s_vtable;

    Bridge m_bridge;
    File m_file;
    Span<const std::byte> m_memory;
    std::error_code m_error;
    std::uint64_t m_position = 0;
    std::uint64_t m_size = 0;
    // Seeks are deferred to the next transfer, since most of them return to where the
    // file already is and a real seek discards its buffer. Empty if unknown.
    std::optional<std::uint64_t> m_filePosition;
}; // class ZipStream

} // namespace rad::detail
