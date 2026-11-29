#include <rad/IO/BinaryReader.h>
#include <rad/IO/BinaryWriter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>
#include <vector>

namespace
{

static_assert(!std::is_constructible_v<rad::BinaryReader, std::vector<std::byte>>);
static_assert(!std::is_constructible_v<rad::BinaryReader, std::array<std::byte, 4>>);

template <typename T>
void ExpectValue(const rad::Result<T>& result, std::type_identity_t<T> expected)
{
    ASSERT_TRUE(result) << result.error().message();
    EXPECT_EQ(result.value(), expected);
}

} // namespace

TEST(BinaryReader, ReadsFixedWidthIntegers)
{
    // Check both byte orders at unaligned offsets, including high bits and signed values.
    {
        alignas(std::uint64_t) constexpr std::array<std::uint8_t, 58> bytes{
            0xA5,
            0x12, 0xAB, 0xAB, 0x12,
            0xEF, 0xCD, 0xAB, 0x89, 0x89, 0xAB, 0xCD, 0xEF,
            0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10,
            0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
            0xCC, 0xED, 0xED, 0xCC,
            0xFE, 0xDC, 0xBA, 0x99, 0x99, 0xBA, 0xDC, 0xFE,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x80,
        };
        rad::BinaryReader reader(std::as_bytes(std::span{bytes}));
        ExpectValue(reader.ReadU8(), 0xA5);
        ExpectValue(reader.ReadU16BE(), 0x12AB);
        ExpectValue(reader.ReadU16LE(), 0x12AB);
        ExpectValue(reader.ReadU32LE(), 0x89ABCDEF);
        ExpectValue(reader.ReadU32BE(), 0x89ABCDEF);
        ExpectValue(reader.ReadU64BE(), 0xFEDCBA9876543210);
        ExpectValue(reader.ReadU64LE(), 0xFEDCBA9876543210);
        ExpectValue(reader.ReadI16LE(), -0x1234);
        ExpectValue(reader.ReadI16BE(), -0x1234);
        ExpectValue(reader.ReadI32BE(), -0x1234567);
        ExpectValue(reader.ReadI32LE(), -0x1234567);
        ExpectValue(reader.ReadI64LE(), std::numeric_limits<std::int64_t>::min());
        ExpectValue(reader.ReadI64BE(), std::numeric_limits<std::int64_t>::min());
        ExpectValue(reader.ReadI8(), std::numeric_limits<std::int8_t>::min());
        EXPECT_EQ(reader.Position(), bytes.size());
        EXPECT_EQ(reader.Remaining(), 0u);
    }
}

TEST(BinaryReader, SliceAndSkipWithoutConsumingOnFailure)
{
    // Failed reads and skips leave the same bytes available for a retry.
    {
        std::array bytes{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
        rad::BinaryReader reader(bytes);
        ASSERT_TRUE(reader.Skip(1));

        const auto integer = reader.ReadU32BE();
        ASSERT_FALSE(integer);
        EXPECT_EQ(integer.error(), std::errc::message_size);
        const auto oversizedRead = reader.ReadBytes(std::numeric_limits<std::size_t>::max());
        ASSERT_FALSE(oversizedRead);
        EXPECT_EQ(oversizedRead.error(), std::errc::message_size);
        const auto oversizedSkip = reader.Skip(std::numeric_limits<std::size_t>::max());
        ASSERT_FALSE(oversizedSkip);
        EXPECT_EQ(oversizedSkip.error(), std::errc::message_size);
        EXPECT_EQ(reader.Position(), 1u);
        EXPECT_EQ(reader.Remaining(), 3u);

        const auto slice = reader.ReadBytes(3);
        ASSERT_TRUE(slice);
        EXPECT_EQ(slice.value().data(), bytes.data() + 1);
        EXPECT_EQ(slice.value().size(), 3u);
        EXPECT_EQ(reader.Position(), bytes.size());
    }

    // A zero-length operation succeeds even on an empty buffer.
    {
        rad::BinaryReader reader(std::span<const std::byte>{});
        ASSERT_TRUE(reader.Skip(0));
        const auto slice = reader.ReadBytes(0);
        ASSERT_TRUE(slice);
        EXPECT_TRUE(slice.value().empty());
        const auto read = reader.ReadU8();
        ASSERT_FALSE(read);
        EXPECT_EQ(read.error(), std::errc::message_size);
        EXPECT_EQ(reader.Position(), 0u);
    }
}

TEST(BinaryReader, ReadsLengthPrefixedRecord)
{
    constexpr std::uint8_t version = 1;
    constexpr std::array payload{std::byte{0x41}, std::byte{0}, std::byte{0xFF}};
    constexpr auto payloadSize = static_cast<std::uint16_t>(payload.size());
    constexpr auto headerSize = sizeof(version) + sizeof(payloadSize);
    std::array<std::byte, headerSize + payload.size()> buffer{};
    rad::BinaryWriter writer(buffer);
    ASSERT_TRUE(writer.WriteU8(version));
    ASSERT_TRUE(writer.WriteU16LE(payloadSize));
    ASSERT_TRUE(writer.WriteBytes(payload));
    const auto written = writer.WrittenBytes();
    ASSERT_EQ(written.size(), buffer.size());

    // The decoded length determines the payload slice.
    {
        rad::BinaryReader reader(written);
        ExpectValue(reader.ReadU8(), version);
        const auto size = reader.ReadU16LE();
        ASSERT_TRUE(size);
        EXPECT_EQ(size.value(), payloadSize);
        const auto bytes = reader.ReadBytes(size.value());
        ASSERT_TRUE(bytes);
        EXPECT_TRUE(std::ranges::equal(bytes.value(), payload));
        EXPECT_EQ(reader.Remaining(), 0u);
    }

    // A truncated payload does not invalidate the header or consume payload bytes.
    {
        rad::BinaryReader reader(written.first(written.size() - 1));
        ExpectValue(reader.ReadU8(), version);
        const auto size = reader.ReadU16LE();
        ASSERT_TRUE(size);
        EXPECT_EQ(size.value(), payloadSize);
        EXPECT_EQ(reader.Position(), headerSize);
        const auto bytes = reader.ReadBytes(size.value());
        ASSERT_FALSE(bytes);
        EXPECT_EQ(bytes.error(), std::errc::message_size);
        EXPECT_EQ(reader.Position(), headerSize);
        EXPECT_EQ(reader.Remaining(), payload.size() - 1);
    }
}
