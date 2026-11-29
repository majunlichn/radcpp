#include <rad/IO/BinaryReader.h>

namespace rad
{

Result<void> BinaryReader::Skip(std::size_t count) noexcept
{
    if (count > Remaining())
    {
        return Failure(std::errc::message_size);
    }
    m_position += count;
    return Success();
}

Result<std::span<const std::byte>> BinaryReader::ReadBytes(std::size_t count) noexcept
{
    const auto start = m_position;
    const auto skipped = Skip(count);
    if (!skipped)
    {
        return Failure(skipped.error());
    }
    return Success(m_bytes.subspan(start, count));
}

template <typename T, std::endian Order>
Result<T> BinaryReader::ReadInteger() noexcept
{
    const auto read = ReadBytes(sizeof(T));
    if (!read)
    {
        return Failure(read.error());
    }

    const auto bytes = read.value();
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i)
    {
        const auto index = Order == std::endian::big ? i : sizeof(T) - 1 - i;
        value = (value << 8) | std::to_integer<std::uint64_t>(bytes[index]);
    }
    return Success(static_cast<T>(value));
}

Result<std::uint8_t> BinaryReader::ReadU8() noexcept
{
    return ReadInteger<std::uint8_t, std::endian::big>();
}

Result<std::uint16_t> BinaryReader::ReadU16LE() noexcept
{
    return ReadInteger<std::uint16_t, std::endian::little>();
}

Result<std::uint16_t> BinaryReader::ReadU16BE() noexcept
{
    return ReadInteger<std::uint16_t, std::endian::big>();
}

Result<std::uint32_t> BinaryReader::ReadU32LE() noexcept
{
    return ReadInteger<std::uint32_t, std::endian::little>();
}

Result<std::uint32_t> BinaryReader::ReadU32BE() noexcept
{
    return ReadInteger<std::uint32_t, std::endian::big>();
}

Result<std::uint64_t> BinaryReader::ReadU64LE() noexcept
{
    return ReadInteger<std::uint64_t, std::endian::little>();
}

Result<std::uint64_t> BinaryReader::ReadU64BE() noexcept
{
    return ReadInteger<std::uint64_t, std::endian::big>();
}

Result<std::int8_t> BinaryReader::ReadI8() noexcept
{
    return ReadInteger<std::int8_t, std::endian::big>();
}

Result<std::int16_t> BinaryReader::ReadI16LE() noexcept
{
    return ReadInteger<std::int16_t, std::endian::little>();
}

Result<std::int16_t> BinaryReader::ReadI16BE() noexcept
{
    return ReadInteger<std::int16_t, std::endian::big>();
}

Result<std::int32_t> BinaryReader::ReadI32LE() noexcept
{
    return ReadInteger<std::int32_t, std::endian::little>();
}

Result<std::int32_t> BinaryReader::ReadI32BE() noexcept
{
    return ReadInteger<std::int32_t, std::endian::big>();
}

Result<std::int64_t> BinaryReader::ReadI64LE() noexcept
{
    return ReadInteger<std::int64_t, std::endian::little>();
}

Result<std::int64_t> BinaryReader::ReadI64BE() noexcept
{
    return ReadInteger<std::int64_t, std::endian::big>();
}

} // namespace rad
