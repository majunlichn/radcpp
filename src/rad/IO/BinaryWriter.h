#pragma once

#include <rad/Core/Result.h>
#include <rad/Core/Span.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace rad
{

// Writes sequentially to a caller-owned contiguous byte buffer, without growing it.
// The buffer must outlive the writer and any views returned by WrittenBytes().
// Insufficient capacity returns std::errc::no_buffer_space without changing bytes or position.
class BinaryWriter
{
public:
    explicit constexpr BinaryWriter(std::span<std::byte> bytes) noexcept :
        m_bytes(bytes)
    {
    }

    [[nodiscard]] std::size_t Position() const noexcept { return m_position; }
    [[nodiscard]] std::size_t Remaining() const noexcept { return m_bytes.size() - m_position; }
    [[nodiscard]] std::span<const std::byte> WrittenBytes() const noexcept
    {
        return m_bytes.first(m_position);
    }

    // The source may overlap the destination.
    [[nodiscard]] Result<void> WriteBytes(Span<const std::byte> bytes) noexcept;
    // Writes count zero bytes at the cursor. A count of zero is a no-op.
    [[nodiscard]] Result<void> WriteZeros(std::size_t count) noexcept;

    [[nodiscard]] Result<void> WriteU8(std::uint8_t value) noexcept;
    [[nodiscard]] Result<void> WriteU16LE(std::uint16_t value) noexcept;
    [[nodiscard]] Result<void> WriteU16BE(std::uint16_t value) noexcept;
    [[nodiscard]] Result<void> WriteU32LE(std::uint32_t value) noexcept;
    [[nodiscard]] Result<void> WriteU32BE(std::uint32_t value) noexcept;
    [[nodiscard]] Result<void> WriteU64LE(std::uint64_t value) noexcept;
    [[nodiscard]] Result<void> WriteU64BE(std::uint64_t value) noexcept;
    [[nodiscard]] Result<void> WriteI8(std::int8_t value) noexcept;
    [[nodiscard]] Result<void> WriteI16LE(std::int16_t value) noexcept;
    [[nodiscard]] Result<void> WriteI16BE(std::int16_t value) noexcept;
    [[nodiscard]] Result<void> WriteI32LE(std::int32_t value) noexcept;
    [[nodiscard]] Result<void> WriteI32BE(std::int32_t value) noexcept;
    [[nodiscard]] Result<void> WriteI64LE(std::int64_t value) noexcept;
    [[nodiscard]] Result<void> WriteI64BE(std::int64_t value) noexcept;

private:
    template <typename T, std::endian Order>
    [[nodiscard]] Result<void> WriteInteger(T value) noexcept;

    std::span<std::byte> m_bytes;
    std::size_t m_position = 0;
}; // class BinaryWriter

} // namespace rad
