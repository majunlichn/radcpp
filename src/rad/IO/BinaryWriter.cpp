#include <rad/IO/BinaryWriter.h>

#include <array>
#include <cstring>
#include <type_traits>

namespace rad
{

Result<void> BinaryWriter::WriteBytes(Span<const std::byte> bytes) noexcept
{
    if (bytes.size() > Remaining())
    {
        return Failure(std::errc::no_buffer_space);
    }
    if (!bytes.empty())
    {
        std::memmove(m_bytes.data() + m_position, bytes.data(), bytes.size());
        m_position += bytes.size();
    }
    return Success();
}

Result<void> BinaryWriter::WriteZeros(std::size_t count) noexcept
{
    if (count > Remaining())
    {
        return Failure(std::errc::no_buffer_space);
    }
    if (count != 0)
    {
        std::memset(m_bytes.data() + m_position, 0, count);
        m_position += count;
    }
    return Success();
}

template <typename T, std::endian Order>
Result<void> BinaryWriter::WriteInteger(T value) noexcept
{
    std::array<std::byte, sizeof(T)> bytes;
    std::uint64_t bits = static_cast<std::make_unsigned_t<T>>(value);
    for (std::size_t i = 0; i < bytes.size(); ++i)
    {
        const auto index = Order == std::endian::little ? i : bytes.size() - 1 - i;
        bytes[index] = static_cast<std::byte>(bits & 0xFFu);
        bits >>= 8;
    }
    return WriteBytes(bytes);
}

Result<void> BinaryWriter::WriteU8(std::uint8_t value) noexcept
{
    return WriteInteger<std::uint8_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteU16LE(std::uint16_t value) noexcept
{
    return WriteInteger<std::uint16_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteU16BE(std::uint16_t value) noexcept
{
    return WriteInteger<std::uint16_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteU32LE(std::uint32_t value) noexcept
{
    return WriteInteger<std::uint32_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteU32BE(std::uint32_t value) noexcept
{
    return WriteInteger<std::uint32_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteU64LE(std::uint64_t value) noexcept
{
    return WriteInteger<std::uint64_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteU64BE(std::uint64_t value) noexcept
{
    return WriteInteger<std::uint64_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteI8(std::int8_t value) noexcept
{
    return WriteInteger<std::int8_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteI16LE(std::int16_t value) noexcept
{
    return WriteInteger<std::int16_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteI16BE(std::int16_t value) noexcept
{
    return WriteInteger<std::int16_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteI32LE(std::int32_t value) noexcept
{
    return WriteInteger<std::int32_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteI32BE(std::int32_t value) noexcept
{
    return WriteInteger<std::int32_t, std::endian::big>(value);
}

Result<void> BinaryWriter::WriteI64LE(std::int64_t value) noexcept
{
    return WriteInteger<std::int64_t, std::endian::little>(value);
}

Result<void> BinaryWriter::WriteI64BE(std::int64_t value) noexcept
{
    return WriteInteger<std::int64_t, std::endian::big>(value);
}

} // namespace rad
