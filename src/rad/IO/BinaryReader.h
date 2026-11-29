#pragma once

#include <rad/Core/Result.h>

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

namespace rad
{

// Reads sequentially from a caller-owned contiguous byte buffer, without copying it.
// The buffer must outlive the reader and any views returned by ReadBytes().
// Reading or skipping past the end returns std::errc::message_size without advancing.
class BinaryReader
{
public:
    template <std::ranges::borrowed_range R>
        requires std::constructible_from<std::span<const std::byte>, R>
    explicit constexpr BinaryReader(R&& bytes) noexcept(
        std::is_nothrow_constructible_v<std::span<const std::byte>, R>) :
        m_bytes(std::forward<R>(bytes))
    {
    }

    [[nodiscard]] std::size_t Position() const noexcept { return m_position; }
    [[nodiscard]] std::size_t Remaining() const noexcept { return m_bytes.size() - m_position; }

    [[nodiscard]] Result<void> Skip(std::size_t count) noexcept;
    [[nodiscard]] Result<std::span<const std::byte>> ReadBytes(std::size_t count) noexcept;

    [[nodiscard]] Result<std::uint8_t> ReadU8() noexcept;
    [[nodiscard]] Result<std::uint16_t> ReadU16LE() noexcept;
    [[nodiscard]] Result<std::uint16_t> ReadU16BE() noexcept;
    [[nodiscard]] Result<std::uint32_t> ReadU32LE() noexcept;
    [[nodiscard]] Result<std::uint32_t> ReadU32BE() noexcept;
    [[nodiscard]] Result<std::uint64_t> ReadU64LE() noexcept;
    [[nodiscard]] Result<std::uint64_t> ReadU64BE() noexcept;
    [[nodiscard]] Result<std::int8_t> ReadI8() noexcept;
    [[nodiscard]] Result<std::int16_t> ReadI16LE() noexcept;
    [[nodiscard]] Result<std::int16_t> ReadI16BE() noexcept;
    [[nodiscard]] Result<std::int32_t> ReadI32LE() noexcept;
    [[nodiscard]] Result<std::int32_t> ReadI32BE() noexcept;
    [[nodiscard]] Result<std::int64_t> ReadI64LE() noexcept;
    [[nodiscard]] Result<std::int64_t> ReadI64BE() noexcept;

private:
    template <typename T, std::endian Order>
    [[nodiscard]] Result<T> ReadInteger() noexcept;

    std::span<const std::byte> m_bytes;
    std::size_t m_position = 0;
}; // class BinaryReader

} // namespace rad
