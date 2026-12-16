#include "ZipStream.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace rad::detail
{

mz_stream_vtbl ZipStream::s_vtable = {
    .open = nullptr,
    .is_open = &ZipStream::IsOpenCallback,
    .read = &ZipStream::ReadCallback,
    .write = &ZipStream::WriteCallback,
    .tell = &ZipStream::TellCallback,
    .seek = &ZipStream::SeekCallback,
    .close = &ZipStream::CloseCallback,
    .error = &ZipStream::ErrorCallback,
    .create = nullptr,
    .destroy = nullptr,
    .get_prop_int64 = nullptr,
    .set_prop_int64 = nullptr,
};

ZipStream::ZipStream() noexcept :
    m_bridge{.stream = {.vtbl = &s_vtable, .base = nullptr}, .owner = this}
{
}

void ZipStream::Attach(File file, std::uint64_t size) noexcept
{
    m_file = std::move(file);
    m_memory = {};
    m_error.clear();
    m_position = 0;
    m_size = size;
    m_filePosition.reset();
}

File ZipStream::DetachFile() noexcept
{
    m_filePosition.reset();
    m_position = m_size = 0;
    return std::move(m_file);
}

void ZipStream::Attach(Span<const std::byte> memory) noexcept
{
    static_cast<void>(m_file.Close());
    m_memory = memory;
    m_error.clear();
    m_position = 0;
    m_size = memory.size();
    m_filePosition.reset();
}

Result<void> ZipStream::CloseFile() noexcept
{
    const auto closed = m_file.Close();
    if (m_error)
    {
        return Failure(m_error);
    }
    return closed;
}

void ZipStream::Fail(std::error_code error) noexcept
{
    if (!m_error)
    {
        m_error = error;
    }
}

ZipStream& ZipStream::Owner(void* stream) noexcept
{
    return *static_cast<Bridge*>(stream)->owner;
}

std::int32_t ZipStream::IsOpenCallback(void*)
{
    return MZ_OK;
}

std::int32_t ZipStream::ReadCallback(void* stream, void* buffer, std::int32_t size)
{
    auto& self = Owner(stream);
    if (self.m_error)
    {
        return MZ_READ_ERROR;
    }
    if (size <= 0)
    {
        return 0;
    }
    auto count = static_cast<std::size_t>(size);
    if (!self.m_file.IsOpen())
    {
        if (self.m_position >= self.m_memory.size())
        {
            return 0;
        }
        count = static_cast<std::size_t>(
            std::min<std::uint64_t>(count, self.m_memory.size() - self.m_position));
        std::memcpy(buffer, self.m_memory.data() + self.m_position, count);
        self.m_position += count;
        return static_cast<std::int32_t>(count);
    }

    if (!self.SyncFilePosition())
    {
        return MZ_SEEK_ERROR;
    }
    const auto read = self.m_file.Read({static_cast<std::byte*>(buffer), count});
    if (!read)
    {
        self.Fail(read.error());
        self.m_filePosition.reset();
        return MZ_READ_ERROR;
    }
    self.m_position += read.value();
    self.m_filePosition = self.m_position;
    return static_cast<std::int32_t>(read.value());
}

std::int32_t ZipStream::WriteCallback(void* stream, const void* buffer, std::int32_t size)
{
    auto& self = Owner(stream);
    if (self.m_error)
    {
        return MZ_WRITE_ERROR;
    }
    if (size <= 0)
    {
        return 0;
    }
    if (!self.m_file.IsOpen())
    {
        self.Fail(std::make_error_code(std::errc::bad_file_descriptor));
        return MZ_WRITE_ERROR;
    }
    if (!self.SyncFilePosition())
    {
        return MZ_SEEK_ERROR;
    }
    const auto count = static_cast<std::size_t>(size);
    if (const auto written = self.m_file.Write({static_cast<const std::byte*>(buffer), count});
        !written)
    {
        self.Fail(written.error());
        self.m_filePosition.reset();
        return MZ_WRITE_ERROR;
    }
    self.m_position += count;
    self.m_filePosition = self.m_position;
    self.m_size = std::max(self.m_size, self.m_position);
    return size;
}

std::int64_t ZipStream::TellCallback(void* stream)
{
    return static_cast<std::int64_t>(Owner(stream).m_position);
}

std::int32_t ZipStream::SeekCallback(void* stream, std::int64_t offset, std::int32_t origin)
{
    auto& self = Owner(stream);
    std::uint64_t base = 0;
    switch (origin)
    {
    case MZ_SEEK_SET:
        break;
    case MZ_SEEK_CUR:
        base = self.m_position;
        break;
    case MZ_SEEK_END:
        base = self.m_size;
        break;
    default:
        return MZ_SEEK_ERROR;
    }
    // Positions stay within int64_t, as minizip-ng and File::Seek both use signed offsets.
    constexpr auto maximum = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (offset < 0 ? base < 0 - static_cast<std::uint64_t>(offset)
                   : static_cast<std::uint64_t>(offset) > maximum - base)
    {
        return MZ_SEEK_ERROR;
    }
    self.m_position = base + static_cast<std::uint64_t>(offset);
    return MZ_OK;
}

std::int32_t ZipStream::CloseCallback(void*)
{
    return MZ_OK;
}

std::int32_t ZipStream::ErrorCallback(void* stream)
{
    return Owner(stream).m_error ? MZ_STREAM_ERROR : MZ_OK;
}

bool ZipStream::SyncFilePosition() noexcept
{
    if (m_filePosition == m_position)
    {
        return true;
    }
    m_filePosition.reset();
    if (const auto sought = m_file.Seek(static_cast<std::int64_t>(m_position)); !sought)
    {
        Fail(sought.error());
        return false;
    }
    m_filePosition = m_position;
    return true;
}

} // namespace rad::detail
