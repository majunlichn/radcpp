#include <rad/Core/Unicode.h>

#include <gtest/gtest.h>

#if RAD_ENABLE_ICU
#include <stdexcept>
#endif
#include <string>

TEST(Unicode, DecodesUtf8)
{
    rad::Utf8Decoder decoder{std::string_view{"A\0\xC2\xA2\xE2\x82\xAC\xF0\x90\x8D\x88", 11}};
    ASSERT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'A'});
    EXPECT_EQ(decoder.Position(), 1);
    ASSERT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'\0'});
    ASSERT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'\u00A2'});
    ASSERT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'\u20AC'});
    ASSERT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'\U00010348'});
    EXPECT_FALSE(decoder.Error());
    EXPECT_EQ(decoder.Position(), 11);
    EXPECT_EQ(decoder.NextCodePoint(), std::nullopt);

    rad::Utf8Decoder empty{std::u8string_view{}};
    EXPECT_EQ(empty.NextCodePoint(), std::nullopt);
    EXPECT_FALSE(empty.Error());
}

TEST(Unicode, DecoderReportsInvalidAndIncompleteSequences)
{
    for (const std::string_view invalid :
         {"\x80", "\xC0\x80", "\xC2"
                        "A",
          "\xE0\x80\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80"})
    {
        rad::Utf8Decoder decoder{invalid};
        EXPECT_EQ(decoder.NextCodePoint(), std::nullopt);
        EXPECT_EQ(decoder.Error(), rad::Utf8DecodeError::InvalidSequence);
        EXPECT_EQ(decoder.Position(), 0);
        EXPECT_EQ(decoder.NextCodePoint(), std::nullopt);
        EXPECT_EQ(decoder.Position(), 0);
    }

    for (const std::string_view incomplete : {"\xC2", "\xE2\x82", "\xF0\x90\x8D"})
    {
        rad::Utf8Decoder decoder{incomplete};
        EXPECT_EQ(decoder.NextCodePoint(), std::nullopt);
        EXPECT_EQ(decoder.Error(), rad::Utf8DecodeError::IncompleteSequence);
        EXPECT_EQ(decoder.Position(), 0);
    }
}

TEST(Unicode, ValidatesUtf8)
{
    EXPECT_TRUE(rad::IsValidUtf8("Hello, \xCF\x80 \xF0\x9F\x98\x80"));
    EXPECT_TRUE(rad::IsValidUtf8(""));

    EXPECT_FALSE(rad::IsValidUtf8("\x80"));
    EXPECT_FALSE(rad::IsValidUtf8("\xC0\x80"));
    EXPECT_FALSE(rad::IsValidUtf8("\xED\xA0\x80"));
    EXPECT_FALSE(rad::IsValidUtf8("\xF4\x90\x80\x80"));
    EXPECT_FALSE(rad::IsValidUtf8("\xF0\x9F\x98"));

    rad::Utf8Decoder decoder{u8"\U0001F600"};
    EXPECT_EQ(decoder.NextCodePoint(), std::optional<char32_t>{U'\U0001F600'});
    EXPECT_FALSE(decoder.Error());
    EXPECT_EQ(decoder.NextCodePoint(), std::nullopt);
}

#if RAD_ENABLE_ICU
TEST(Unicode, CaseConversions)
{
    // Full mappings can expand one code point into multiple code points.
    EXPECT_EQ(rad::Utf8Upper("Stra\xC3\x9F"
                             "e"),
              "STRASSE");
    EXPECT_EQ(rad::Utf8Lower("CAF\xC3\x89"), "caf\xC3\xA9");
    EXPECT_EQ(rad::Utf8Lower("\xCE\xA3"), "\xCF\x83");

    EXPECT_EQ(rad::Utf8Upper(""), "");
    EXPECT_EQ(rad::Utf8Lower(""), "");
    EXPECT_EQ(rad::Utf8CaseFold(""), "");
}

TEST(Unicode, CaseFolding)
{
    EXPECT_EQ(rad::Utf8CaseFold("Stra\xC3\x9F"
                                "e"),
              "strasse");
    EXPECT_EQ(rad::Utf8CaseFold("\xCE\xA3\xCF\x82"), "\xCF\x83\xCF\x83");

    EXPECT_TRUE(rad::Utf8CaseEqual("Stra\xC3\x9F"
                                   "e",
                                   "STRASSE"));
    EXPECT_TRUE(rad::Utf8CaseEqual("\xCF\x82", "\xCF\x83"));
    EXPECT_TRUE(rad::Utf8CaseEqual("\xC4\xB0", "i\xCC\x87"));
    EXPECT_TRUE(rad::Utf8CaseEqual(
        "\xF0\x90\x90\x80",
        "\xF0\x90\x90\xA8"));
    EXPECT_FALSE(rad::Utf8CaseEqual("alpha", "beta"));

    // Case folding alone intentionally does not perform canonical normalization.
    EXPECT_FALSE(rad::Utf8CaseEqual("\xC3\xA9", "e\xCC\x81"));
}

TEST(Unicode, CaseOperationsRejectInvalidUtf8)
{
    const std::string invalid{"valid\0\x80", 7};
    EXPECT_THROW(static_cast<void>(rad::Utf8Upper(invalid)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rad::Utf8Lower(invalid)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rad::Utf8CaseFold(invalid)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rad::Utf8CaseEqual("valid", invalid)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rad::Utf8CaseEqual(invalid, "valid")), std::invalid_argument);
}
#endif

TEST(Unicode, EncodingConversions)
{
    const std::string str = "Hello, \xCF\x80 \xF0\x9F\x98\x80";
    const std::u8string utf8 = u8"Hello, \u03C0 \U0001F600";
    const std::u16string utf16 = u"Hello, \u03C0 \U0001F600";
    const std::u32string utf32 = U"Hello, \u03C0 \U0001F600";

    EXPECT_EQ(rad::Utf8ToUtf16(str), utf16);
    EXPECT_EQ(rad::Utf8ToUtf16(utf8), utf16);
    EXPECT_EQ(rad::Utf16ToUtf8(utf16), str);
    EXPECT_EQ(rad::Utf16ToUtf8Char8(utf16).compare(utf8), 0);

    EXPECT_EQ(rad::Utf8ToUtf32(str), utf32);
    EXPECT_EQ(rad::Utf8ToUtf32(utf8), utf32);
    EXPECT_EQ(rad::Utf32ToUtf8(utf32), str);
    EXPECT_EQ(rad::Utf32ToUtf8Char8(utf32).compare(utf8), 0);

    EXPECT_EQ(rad::Utf16ToUtf32(utf16), utf32);
    EXPECT_EQ(rad::Utf32ToUtf16(utf32), utf16);

    const std::wstring wide = rad::Utf8ToWide(str);
    EXPECT_EQ(rad::Utf8ToWide(utf8), wide);
    EXPECT_EQ(rad::WideToUtf8(wide), str);
    EXPECT_EQ(rad::WideToUtf8Char8(wide).compare(utf8), 0);
    EXPECT_EQ(rad::WideToUtf16(wide), utf16);
    EXPECT_EQ(rad::WideToUtf32(wide), utf32);

    EXPECT_EQ(rad::Utf16ToWide(utf16), wide);
    EXPECT_EQ(rad::Utf32ToWide(utf32), wide);

    EXPECT_TRUE(rad::Utf8ToUtf16("").empty());
    EXPECT_TRUE(rad::Utf8ToUtf16(std::u8string_view{}).empty());
    EXPECT_TRUE(rad::Utf16ToUtf8(u"").empty());
    EXPECT_TRUE(rad::Utf16ToUtf8Char8(u"").empty());
    EXPECT_TRUE(rad::Utf32ToUtf8(U"").empty());
    EXPECT_TRUE(rad::Utf32ToUtf8Char8(U"").empty());
    EXPECT_TRUE(rad::WideToUtf8(L"").empty());
    EXPECT_TRUE(rad::WideToUtf8Char8(L"").empty());
}
