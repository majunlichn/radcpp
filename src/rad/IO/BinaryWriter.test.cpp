#include <rad/IO/BinaryWriter.h>

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <type_traits>
#include <vector>

namespace
{

static_assert(!std::is_constructible_v<rad::BinaryWriter, std::vector<std::byte>>);
static_assert(!std::is_constructible_v<rad::BinaryWriter, const std::array<std::byte, 4>&>);

} // namespace

TEST(BinaryWriter, WritesFixedWidthIntegers)
{
    // Check both byte orders against literal bytes, independently of the reader.
    {
        alignas(std::uint64_t) std::array<std::uint8_t, 59> bytes{};
        bytes.back() = 0xFF;
        const auto buffer = std::as_writable_bytes(std::span{bytes});
        rad::BinaryWriter writer(buffer);
        ASSERT_TRUE(writer.WriteU8(0xA5));
        ASSERT_TRUE(writer.WriteU16LE(0x12AB));
        ASSERT_TRUE(writer.WriteU16BE(0x12AB));
        ASSERT_TRUE(writer.WriteU32BE(0x89ABCDEF));
        ASSERT_TRUE(writer.WriteU32LE(0x89ABCDEF));
        ASSERT_TRUE(writer.WriteU64LE(0xFEDCBA9876543210));
        ASSERT_TRUE(writer.WriteU64BE(0xFEDCBA9876543210));
        ASSERT_TRUE(writer.WriteI16BE(-0x1234));
        ASSERT_TRUE(writer.WriteI16LE(-0x1234));
        ASSERT_TRUE(writer.WriteI32LE(-0x1234567));
        ASSERT_TRUE(writer.WriteI32BE(-0x1234567));
        ASSERT_TRUE(writer.WriteI64BE(std::numeric_limits<std::int64_t>::min()));
        ASSERT_TRUE(writer.WriteI64LE(std::numeric_limits<std::int64_t>::min()));
        ASSERT_TRUE(writer.WriteI8(std::numeric_limits<std::int8_t>::min()));

        constexpr std::array<std::uint8_t, 59> expected{
            0xA5,
            0xAB, 0x12, 0x12, 0xAB,
            0x89, 0xAB, 0xCD, 0xEF, 0xEF, 0xCD, 0xAB, 0x89,
            0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
            0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10,
            0xED, 0xCC, 0xCC, 0xED,
            0x99, 0xBA, 0xDC, 0xFE, 0xFE, 0xDC, 0xBA, 0x99,
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
            0x80,
            0xFF,
        };
        EXPECT_EQ(bytes, expected);
        EXPECT_EQ(writer.Position(), bytes.size() - 1);
        EXPECT_EQ(writer.Remaining(), 1u);
        EXPECT_EQ(writer.WrittenBytes().data(), buffer.data());
        EXPECT_EQ(writer.WrittenBytes().size(), bytes.size() - 1);
    }
}

TEST(BinaryWriter, WritesBytesWithoutPartialChanges)
{
    // Oversized writes preserve existing bytes and leave room for an overlapping copy.
    {
        std::array<std::uint8_t, 5> bytes{1, 2, 3, 4, 5};
        const auto buffer = std::as_writable_bytes(std::span{bytes});
        rad::BinaryWriter writer(buffer);
        ASSERT_TRUE(writer.WriteU8(9));
        const auto before = bytes;

        const auto integer = writer.WriteU64LE(0);
        ASSERT_FALSE(integer);
        EXPECT_EQ(integer.error(), std::errc::no_buffer_space);
        EXPECT_EQ(bytes, before);
        EXPECT_EQ(writer.Position(), 1u);
        const auto block = writer.WriteBytes(buffer);
        ASSERT_FALSE(block);
        EXPECT_EQ(block.error(), std::errc::no_buffer_space);
        EXPECT_EQ(bytes, before);
        EXPECT_EQ(writer.Position(), 1u);

        ASSERT_TRUE(writer.WriteBytes(buffer.first(4)));
        const std::array<std::uint8_t, 5> expected{9, 9, 2, 3, 4};
        EXPECT_EQ(bytes, expected);
        EXPECT_EQ(writer.Position(), bytes.size());
        EXPECT_EQ(writer.Remaining(), 0u);
    }

    // A zero-length write does not access the buffer.
    {
        rad::BinaryWriter writer(std::span<std::byte>{});
        EXPECT_TRUE(writer.WriteBytes(std::span<const std::byte>{}));
        EXPECT_TRUE(writer.WrittenBytes().empty());
        EXPECT_EQ(writer.Position(), 0u);
    }
}

TEST(BinaryWriter, WritesZeroPadding)
{
    // Padding clears only the requested bytes between consecutive fields.
    {
        std::array<std::uint8_t, 6> bytes{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
        rad::BinaryWriter writer(std::as_writable_bytes(std::span{bytes}));
        ASSERT_TRUE(writer.WriteU8(0x12));
        ASSERT_TRUE(writer.WriteZeros(3));
        EXPECT_EQ(writer.WrittenBytes().size(), 4u);
        const std::array<std::uint8_t, 6> padded{0x12, 0, 0, 0, 0xFF, 0xFF};
        EXPECT_EQ(bytes, padded);

        ASSERT_TRUE(writer.WriteU16LE(0x3456));
        const std::array<std::uint8_t, 6> expected{0x12, 0, 0, 0, 0x56, 0x34};
        EXPECT_EQ(bytes, expected);
    }

    // An oversized request leaves the buffer intact so exact-fit padding can be retried.
    {
        std::array<std::uint8_t, 3> bytes{1, 2, 3};
        rad::BinaryWriter writer(std::as_writable_bytes(std::span{bytes}));
        ASSERT_TRUE(writer.WriteU8(9));
        const auto before = bytes;
        const auto result = writer.WriteZeros(std::numeric_limits<std::size_t>::max());
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error(), std::errc::no_buffer_space);
        EXPECT_EQ(bytes, before);
        EXPECT_EQ(writer.Position(), 1u);

        ASSERT_TRUE(writer.WriteZeros(2));
        const std::array<std::uint8_t, 3> expected{9, 0, 0};
        EXPECT_EQ(bytes, expected);
        EXPECT_EQ(writer.Remaining(), 0u);
    }

    // Zero padding needs no backing storage when the count is zero.
    {
        rad::BinaryWriter writer(std::span<std::byte>{});
        EXPECT_TRUE(writer.WriteZeros(0));
        EXPECT_TRUE(writer.WrittenBytes().empty());
    }
}
