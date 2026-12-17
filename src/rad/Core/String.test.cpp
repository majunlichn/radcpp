#include <rad/Core/String.h>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

TEST(CStringView, PreservesTermination)
{
    static_assert(!std::is_constructible_v<rad::cstring_view, std::nullptr_t>);
    static_assert(!std::is_constructible_v<rad::cstring_view, std::string_view>);
    constexpr rad::cstring_view empty;
    static_assert(empty.empty() && empty.c_str()[0] == '\0');

    rad::cstring_view view = "prefix-tail";
    view.remove_prefix(7);
    EXPECT_STREQ(view.c_str(), "tail");
    view.remove_prefix(view.size());
    EXPECT_EQ(view, empty);
    EXPECT_STREQ(view.c_str(), "");
}

TEST(CStringView, EmbeddedNulls)
{
    const std::string text{"a\0b", 3};
    const rad::cstring_view full = text;
    const rad::cstring_view first = text.c_str();
    EXPECT_EQ(full.data(), text.data());
    EXPECT_EQ(std::string_view(full), text);
    EXPECT_EQ(first, rad::cstring_view("a"));
    EXPECT_NE(full, first);
}

TEST(String, AsciiClassification)
{
    for (char value = '0'; value <= '9'; ++value)
    {
        EXPECT_TRUE(rad::IsAsciiDigit(value));
        EXPECT_TRUE(rad::IsAsciiAlnum(value));
        EXPECT_FALSE(rad::IsAsciiAlpha(value));
    }
    for (char value = 'A'; value <= 'Z'; ++value)
    {
        EXPECT_TRUE(rad::IsAsciiAlpha(value));
        EXPECT_TRUE(rad::IsAsciiAlnum(value));
        EXPECT_FALSE(rad::IsAsciiDigit(value));
    }
    for (char value = 'a'; value <= 'z'; ++value)
    {
        EXPECT_TRUE(rad::IsAsciiAlpha(value));
        EXPECT_TRUE(rad::IsAsciiAlnum(value));
        EXPECT_FALSE(rad::IsAsciiDigit(value));
    }

    for (char value : std::string_view{" \t\n\v\f\r"})
    {
        EXPECT_TRUE(rad::IsAsciiSpace(value));
    }
    EXPECT_FALSE(rad::IsAsciiSpace('\0'));
    EXPECT_FALSE(rad::IsAsciiSpace(static_cast<char>(0xA0)));
    EXPECT_FALSE(rad::IsAsciiDigit(static_cast<char>(0xB2)));
    EXPECT_FALSE(rad::IsAsciiAlpha(static_cast<char>(0xE9)));
    EXPECT_FALSE(rad::IsAsciiAlnum(static_cast<char>(0xFF)));

    static_assert(rad::IsAsciiSpace(' '));
    static_assert(rad::IsAsciiDigit('7'));
    static_assert(rad::IsAsciiAlpha('Z'));
    static_assert(rad::IsAsciiAlnum('a'));
}

TEST(String, AsciiCaseConversion)
{
    EXPECT_EQ(rad::ToAsciiLower('A'), 'a');
    EXPECT_EQ(rad::ToAsciiLower('Z'), 'z');
    EXPECT_EQ(rad::ToAsciiLower('a'), 'a');
    EXPECT_EQ(rad::ToAsciiLower('0'), '0');
    EXPECT_EQ(rad::ToAsciiUpper('a'), 'A');
    EXPECT_EQ(rad::ToAsciiUpper('z'), 'Z');
    EXPECT_EQ(rad::ToAsciiUpper('A'), 'A');
    EXPECT_EQ(rad::ToAsciiUpper('0'), '0');
    EXPECT_EQ(rad::ToAsciiLower(static_cast<char>(0xC0)), static_cast<char>(0xC0));
    EXPECT_EQ(rad::ToAsciiUpper(static_cast<char>(0xE0)), static_cast<char>(0xE0));

    static_assert(rad::ToAsciiLower('F') == 'f');
    static_assert(rad::ToAsciiUpper('f') == 'F');
}

TEST(String, Split)
{
    EXPECT_EQ(
        rad::StrSplit("alpha,beta,gamma", ","),
        (std::vector<std::string>{"alpha", "beta", "gamma"}));
    EXPECT_EQ(
        rad::StrSplit("alpha,,gamma,", ","), (std::vector<std::string>{"alpha", "", "gamma", ""}));
    EXPECT_EQ(
        rad::StrSplit("alpha,,gamma,", ",", true), (std::vector<std::string>{"alpha", "gamma"}));
    EXPECT_EQ(
        rad::StrSplit("alpha;beta,gamma", ",;"),
        (std::vector<std::string>{"alpha", "beta", "gamma"}));
    EXPECT_EQ(
        rad::StrSplit(";alpha,,gamma;", ",;", true), (std::vector<std::string>{"alpha", "gamma"}));
    EXPECT_EQ(rad::StrSplit("alpha", ""), (std::vector<std::string>{"alpha"}));
}

TEST(String, SliceView)
{
    // Clip extreme indices without overflowing, including on an empty view.
    constexpr auto minIndex = std::numeric_limits<std::ptrdiff_t>::min();
    static_assert(rad::StrSliceView("abc", minIndex) == "abc");
    static_assert(rad::StrSliceView("abc", 0, minIndex).empty());
    static_assert(rad::StrSliceView({}, -1).empty());
    static_assert(rad::StrSliceView("abc", 3, 1).empty());
    static_assert(rad::StrSliceView("abc", 4).empty());

    // The slice aliases the original bytes, including embedded NULs.
    const std::string str{"ab\0cd", 5};
    const auto slice = rad::StrSliceView(str, 1, -1);
    EXPECT_EQ(slice.data(), str.data() + 1);
    EXPECT_EQ(slice, (std::string_view{"b\0c", 3}));
    EXPECT_EQ(rad::StrSliceView(str, -2), "cd");
}

TEST(String, Count)
{
    static_assert(noexcept(rad::StrCount("alpha", 'a')));
    static_assert(noexcept(rad::StrCount("alpha", "a")));

    EXPECT_EQ(rad::StrCount("", 'a'), 0);
    EXPECT_EQ(rad::StrCount("abracadabra", 'a'), 5);
    EXPECT_EQ(rad::StrCount("abracadabra", 'z'), 0);
    EXPECT_EQ(rad::StrCount("alpha", ""), 6);
    EXPECT_EQ(rad::StrCount("", "a"), 0);
    EXPECT_EQ(rad::StrCount("", ""), 1);
    EXPECT_EQ(rad::StrCount("abracadabra", "bra"), 2);
    EXPECT_EQ(rad::StrCount("abracadabra", "missing"), 0);
    EXPECT_EQ(rad::StrCount("aaaaa", "aa"), 2);

    EXPECT_EQ(rad::StrCount("abracadabra", 'a', 2), 4);
    EXPECT_EQ(rad::StrCount("abracadabra", 'a', 2, 7), 2);
    EXPECT_EQ(rad::StrCount("abracadabra", "bra", 1, 7), 1);
    EXPECT_EQ(rad::StrCount("abcabc", "bc", -5, -1), 1);
    EXPECT_EQ(rad::StrCount("abc", 'a', -20, 20), 1);
    EXPECT_EQ(rad::StrCount("abc", 'a', 3, 0), 0);
    EXPECT_EQ(rad::StrCount("abc", "", 1, 2), 2);
    EXPECT_EQ(rad::StrCount("abc", "", 1, 1), 1);
    EXPECT_EQ(rad::StrCount("abc", "", 2, 1), 0);
    EXPECT_EQ(rad::StrCount("abc", "", 3), 1);
    EXPECT_EQ(rad::StrCount("abc", "", 4), 0);
    EXPECT_EQ(rad::StrCount("abc", "", -8, -9), 1);

    const std::string_view embeddedNulls{"a\0b\0a", 5};
    EXPECT_EQ(rad::StrCount(embeddedNulls, '\0'), 2);
    EXPECT_EQ(rad::StrCount(embeddedNulls, std::string_view{"\0", 1}), 2);
}

TEST(String, ReplaceAll)
{
    EXPECT_EQ(rad::StrReplaceAll("alpha beta alpha", "alpha", "gamma"), "gamma beta gamma");
    EXPECT_EQ(rad::StrReplaceAll("alpha beta", "delta", "gamma"), "alpha beta");
    EXPECT_EQ(rad::StrReplaceAll("alpha beta", " beta", ""), "alpha");
    EXPECT_EQ(rad::StrReplaceAll("alpha", "", "gamma"), "alpha");
}

TEST(String, Equal)
{
    EXPECT_TRUE(rad::StrEqual("alpha", "alpha"));
    EXPECT_FALSE(rad::StrEqual("alpha", "Alpha"));
    EXPECT_FALSE(rad::StrEqual("alpha", "alphabet"));

    const std::string embeddedNull{"alpha\0tail", 10};
    EXPECT_TRUE(
        rad::StrEqual(
            std::string_view{embeddedNull.data(), embeddedNull.size()},
            std::string_view{"alpha\0tail", 10}));
}

TEST(String, CaseInsensitiveEqual)
{
    EXPECT_TRUE(rad::StrCaseEqual("alpha", "Alpha"));
    EXPECT_TRUE(rad::StrCaseEqual("ALPHA", "alpha"));
    EXPECT_FALSE(rad::StrCaseEqual("alpha", "alphabet"));
    EXPECT_FALSE(rad::StrCaseEqual("alpha", "beta"));
    EXPECT_TRUE(rad::StrCaseEqual("\xC0", "\xC0"));
    EXPECT_FALSE(rad::StrCaseEqual("\xC0", "\xE0"));

    const std::string embeddedNull{"alpha\0tail", 10};
    EXPECT_TRUE(
        rad::StrCaseEqual(
            std::string_view{embeddedNull.data(), embeddedNull.size()},
            std::string_view{"ALPHA\0TAIL", 10}));
}

TEST(String, Compare)
{
    EXPECT_EQ(rad::StrCmp("alpha", "alpha"), 0);
    EXPECT_GT(rad::StrCmp("alpha", "ALPHA"), 0);
    EXPECT_LT(rad::StrCmp("alpha", "beta"), 0);
    EXPECT_GT(rad::StrCmp("beta", "alpha"), 0);
    EXPECT_LT(rad::StrCmp("alpha", "alphabet"), 0);
    EXPECT_GT(rad::StrCmp("alphabet", "alpha"), 0);

    const std::string nonNullTerminated = "alphabet";
    EXPECT_EQ(rad::StrCmp(std::string_view{nonNullTerminated.data(), 5}, "alpha"), 0);

    const std::string embeddedNull{"alpha\0tail", 10};
    EXPECT_GT(rad::StrCmp(std::string_view{embeddedNull.data(), embeddedNull.size()}, "alpha"), 0);
}

TEST(String, CaseInsensitiveCompare)
{
    EXPECT_EQ(rad::StrCaseCmp("alpha", "ALPHA"), 0);
    EXPECT_LT(rad::StrCaseCmp("alpha", "beta"), 0);
    EXPECT_GT(rad::StrCaseCmp("beta", "alpha"), 0);
    EXPECT_LT(rad::StrCaseCmp("alpha", "alphabet"), 0);
    EXPECT_GT(rad::StrCaseCmp("alphabet", "alpha"), 0);
    EXPECT_LT(rad::StrCaseCmp("\x80", "\xFF"), 0);

    const std::string nonNullTerminated = "alphabet";
    EXPECT_EQ(rad::StrCaseCmp(std::string_view{nonNullTerminated.data(), 5}, "ALPHA"), 0);

    const std::string embeddedNull{"alpha\0tail", 10};
    EXPECT_EQ(
        rad::StrCaseCmp(
            std::string_view{embeddedNull.data(), embeddedNull.size()},
            std::string_view{"ALPHA\0TAIL", 10}),
        0);
}

TEST(String, ToUpper)
{
    EXPECT_EQ(rad::StrUpper("Alpha Beta 123!"), "ALPHA BETA 123!");
    EXPECT_EQ(rad::StrUpper("ALPHA"), "ALPHA");
    EXPECT_EQ(rad::StrUpper(""), "");
    EXPECT_EQ(rad::StrUpper("\xC0\xE0"), "\xC0\xE0");
}

TEST(String, ToLower)
{
    EXPECT_EQ(rad::StrLower("Alpha Beta 123!"), "alpha beta 123!");
    EXPECT_EQ(rad::StrLower("alpha"), "alpha");
    EXPECT_EQ(rad::StrLower(""), "");
    EXPECT_EQ(rad::StrLower("\xC0\xE0"), "\xC0\xE0");
}

TEST(String, Trim)
{
    EXPECT_EQ(rad::StrTrim(" \talpha beta\r\n"), "alpha beta");
    EXPECT_EQ(rad::StrTrim("alpha  beta"), "alpha  beta");
    EXPECT_EQ(rad::StrTrim(" \t\r\n"), "");
    EXPECT_EQ(rad::StrTrim("alpha"), "alpha");
    EXPECT_EQ(rad::StrTrim("\xA0" "alpha\xA0"), "\xA0" "alpha\xA0");
}

TEST(String, RangeToString)
{
    EXPECT_EQ(rad::RangeToString(std::vector<int>{}), "");
    EXPECT_EQ(rad::RangeToString(std::vector<int>{7}), "7");
    EXPECT_EQ(rad::RangeToString(std::vector<int>{1, 2, 3}), "1, 2, 3");
    EXPECT_EQ(rad::RangeToString(std::vector<int>{1, 2, 3}, "|"), "1|2|3");
    EXPECT_EQ(rad::RangeToString(std::views::iota(0, 4)), "0, 1, 2, 3");

    EXPECT_EQ(rad::RangeToString(std::vector<int>{}, ", ", [](int x) { return x; }), "");
    EXPECT_EQ(
        rad::RangeToString(std::vector<int>{1, 2, 3}, ", ", [](int x) { return x * 10; }),
        "10, 20, 30");
    EXPECT_EQ(rad::RangeToString(std::vector<int>{1, 2, 3}, "|", [](int x) { return x; }), "1|2|3");
    EXPECT_EQ(
        rad::RangeToString(
            std::vector<int>{1, 2, 3}, ", ", [](int x) { return std::to_string(x * 10); }),
        "10, 20, 30");
}

TEST(String, ToBool)
{
    EXPECT_EQ(rad::StrToBool("1"), true);
    EXPECT_EQ(rad::StrToBool("true"), true);
    EXPECT_EQ(rad::StrToBool("TRUE"), true);
    EXPECT_EQ(rad::StrToBool("on"), true);
    EXPECT_EQ(rad::StrToBool(" On "), true);

    EXPECT_EQ(rad::StrToBool("0"), false);
    EXPECT_EQ(rad::StrToBool("false"), false);
    EXPECT_EQ(rad::StrToBool("FALSE"), false);
    EXPECT_EQ(rad::StrToBool("off"), false);
    EXPECT_EQ(rad::StrToBool("\toff\n"), false);

    EXPECT_EQ(rad::StrToBool(""), std::nullopt);
    EXPECT_EQ(rad::StrToBool("2"), std::nullopt);
    EXPECT_EQ(rad::StrToBool("yes"), std::nullopt);
    EXPECT_EQ(rad::StrToBool("ture"), std::nullopt);
}

TEST(String, ToHexString)
{
    const std::array bytes = {std::byte{0x00}, std::byte{0x01}, std::byte{0xab}, std::byte{0xff}};
    EXPECT_EQ(rad::ToHexString(bytes), "0001abff");
    EXPECT_EQ(rad::ToHexString(bytes, rad::HexCase::Upper), "0001ABFF");
    EXPECT_EQ(rad::ToHexString({}), "");
}

TEST(String, IsDomainRFC1035AndRFC1123)
{
    static_assert(noexcept(rad::IsDomainRFC1035("example.com")));
    static_assert(noexcept(rad::IsDomainRFC1123("example.com")));

    constexpr struct
    {
        std::string_view domain;
        bool rfc1035;
        bool rfc1123;
    } cases[] = {
        {"example.com", true, true},
        {"EXAMPLE.COM", true, true},
        {"www.my-host.example", true, true},
        {"a", true, true},
        {"a1", true, true},
        {"localhost", true, true},
        {"a.", true, true},
        {"example.com.", true, true},
        {"a.b.", true, true},
        {"a--b.example", true, true},
        {"xn--bcher-kva.example", true, true},
        {"example.xn--p1ai", true, true},
        {"example.a1", true, true},
        {"3com.com", false, true},
        {"123.example", false, true},
        {"123.456.example", false, true},
        {"0-0.example", false, true},
        {"example.3com", false, true},
        {"example.1a.", false, true},
        {"", false, false},
        {".", false, false},
        {"..", false, false},
        {".example.com", false, false},
        {"example..com", false, false},
        {"example.com..", false, false},
        {"-example.com", false, false},
        {"example-.com", false, false},
        {"example.-com", false, false},
        {"example.com-", false, false},
        {"example.-", false, false},
        {"exam_ple.com", false, false},
        {"_sip._tcp.example.com", false, false},
        {"*.example.com", false, false},
        {" example.com", false, false},
        {"example.com ", false, false},
        {"exam ple.com", false, false},
        {"example.\tcom", false, false},
        {"example.com\r\n", false, false},
        {"https://example.com", false, false},
        {"example.com/path", false, false},
        {"example.com:443", false, false},
        {"user@example.com", false, false},
        {"example\\.com", false, false},
        {"example.com?query", false, false},
        {"123", false, false},
        {"123.", false, false},
        {"example.123", false, false},
        {"example.123.", false, false},
        {"1.2.3.4", false, false},
        {"127.0.0.1.", false, false},
        {"999.999.999.999", false, false},
        {"[127.0.0.1]", false, false},
        {"::1", false, false},
        {"[::1]", false, false},
        {"b\xC3\xBC"
         "cher.example",
         false, false},
        {"example\xE3\x80\x82"
         "com",
         false, false},
        {"example.\xFF", false, false},
    };
    for (const auto& test : cases)
    {
        EXPECT_EQ(rad::IsDomainRFC1035(test.domain), test.rfc1035) << test.domain;
        EXPECT_EQ(rad::IsDomainRFC1123(test.domain), test.rfc1123) << test.domain;
    }

    const std::string label(63, 'a');
    const std::string longest = label + "." + label + "." + label + "." + std::string(61, 'b');
    ASSERT_EQ(longest.size(), 253);

    std::string manyLabels = "a";
    for (int i = 0; i < 126; ++i)
    {
        manyLabels += ".a";
    }
    ASSERT_EQ(manyLabels.size(), 253);

    const std::string_view backing = "example.com.invalid";
    for (const auto validate : {rad::IsDomainRFC1035, rad::IsDomainRFC1123})
    {
        SCOPED_TRACE(validate == rad::IsDomainRFC1035 ? "RFC1035" : "RFC1123");
        EXPECT_TRUE(validate(label));
        EXPECT_TRUE(validate(label + "."));
        EXPECT_TRUE(validate(label + ".example"));
        EXPECT_TRUE(validate("example." + label));
        EXPECT_FALSE(validate(label + "a"));
        EXPECT_FALSE(validate(label + "a."));
        EXPECT_FALSE(validate(label + "a.example"));
        EXPECT_FALSE(validate("example." + label + "a"));
        EXPECT_TRUE(validate(longest));
        EXPECT_TRUE(validate(longest + "."));
        EXPECT_FALSE(validate(longest + "b"));
        EXPECT_FALSE(validate(longest + "b."));
        EXPECT_TRUE(validate(manyLabels));
        EXPECT_TRUE(validate(manyLabels + "."));
        EXPECT_FALSE(validate(manyLabels + ".a"));
        EXPECT_TRUE(validate(backing.substr(0, 11)));
        EXPECT_TRUE(validate(backing.substr(0, 12)));
        EXPECT_FALSE(validate(std::string_view{}));
        EXPECT_FALSE(validate(std::string_view{"exam\0ple.com", 12}));
        EXPECT_FALSE(validate(std::string_view{"example.com\0", 12}));
        EXPECT_FALSE(validate(std::string_view{"\0example.com", 12}));
    }
}

TEST(String, IsEmailRFC5321)
{
    static_assert(noexcept(rad::IsEmailRFC5321("user@example.com")));

    constexpr struct
    {
        std::string_view email;
        bool valid;
    } cases[] = {
        {"user@example.com", true},
        {"User.Name+tag@EXAMPLE.COM", true},
        {"!#$%&'*+-/=?^_`{|}~@example.com", true},
        {"a@b", true},
        {"a@123.456", true},
        {"a@my-host.example", true},
        {"a@xn--bcher-kva.example", true},
        {"\"\"@example.com", true},
        {"\"a..b@c\"@example.com", true},
        {R"("a\"b\\c\ d"@example.com)", true},
        {"user@[0.0.0.0]", true},
        {"user@[255.255.255.255]", true},
        {"user@[001.002.003.004]", true},
        {"user@[IPv6:::]", true},
        {"user@[IPv6:::1]", true},
        {"user@[ipv6:2001:DB8::1]", true},
        {"user@[IPv6:1:2:3:4:5:6:7:8]", true},
        {"user@[IPv6:1:2:3:4:5:6:7::]", true},
        {"user@[IPv6:::ffff:192.0.2.1]", true},
        {"user@[IPv6:1:2:3:4:5:6:192.0.2.1]", true},
        {"user@[IPv6:1:2:3:4:5::192.0.2.1]", true},
        {"", false},
        {"user", false},
        {"@example.com", false},
        {"user@", false},
        {"user@@example.com", false},
        {".user@example.com", false},
        {"user.@example.com", false},
        {"user..name@example.com", false},
        {"user name@example.com", false},
        {"user@example.com ", false},
        {"user(comment)@example.com", false},
        {"User <user@example.com>", false},
        {"<user@example.com>", false},
        {"\"user@example.com", false},
        {"\"user\".name@example.com", false},
        {R"("user\"@example.com)", false},
        {"\"user\tname\"@example.com", false},
        {"user\r\n@example.com", false},
        {"\xC3\xA9@example.com", false},
        {"\"\xC3\xA9\"@example.com", false},
        {"user@exam\xC3\xA9.com", false},
        {"user@.example.com", false},
        {"user@example.com.", false},
        {"user@example..com", false},
        {"user@-example.com", false},
        {"user@example-.com", false},
        {"user@exam_ple.com", false},
        {"user@[]", false},
        {"user@[127.0.0.1", false},
        {"user@[127.0.0]", false},
        {"user@[256.0.0.1]", false},
        {"user@[0001.0.0.1]", false},
        {"user@[IPv6:]", false},
        {"user@[IPv6::]", false},
        {"user@[IPv6:::1::2]", false},
        {"user@[IPv6:1:2:3:4:5:6:7]", false},
        {"user@[IPv6:1:2:3:4:5:6:7:8:9]", false},
        {"user@[IPv6:1:2:3:4:5:6:7:8::]", false},
        {"user@[IPv6:::12345]", false},
        {"user@[IPv6:::gggg]", false},
        {"user@[IPv6:1:2:3:4:5:6::192.0.2.1]", false},
        {"user@[IPv6:::ffff:256.0.0.1]", false},
        {"user@[IPv6:::192.0.2.1:1]", false},
        {"user@[IPv6:fe80::1%eth0]", false},
        {"user@[IPvFuture:abc]", false},
    };
    for (const auto& test : cases)
    {
        EXPECT_EQ(rad::IsEmailRFC5321(test.email), test.valid) << test.email;
    }

    const std::string local(64, 'a');
    EXPECT_TRUE(rad::IsEmailRFC5321(local + "@example.com"));
    EXPECT_FALSE(rad::IsEmailRFC5321(local + "a@example.com"));
    EXPECT_TRUE(rad::IsEmailRFC5321("\"" + std::string(62, 'a') + "\"@example.com"));
    EXPECT_FALSE(rad::IsEmailRFC5321("\"" + std::string(63, 'a') + "\"@example.com"));

    const std::string label(63, 'b');
    EXPECT_TRUE(rad::IsEmailRFC5321("a@" + label + ".com"));
    EXPECT_FALSE(rad::IsEmailRFC5321("a@" + label + "b.com"));

    const std::string domain = label + "." + label + "." + std::string(61, 'c');
    const std::string email = local + "@" + domain;
    ASSERT_EQ(email.size(), 254);
    EXPECT_TRUE(rad::IsEmailRFC5321(email));
    EXPECT_FALSE(rad::IsEmailRFC5321(email + "c"));

    const std::string_view backing = "user@example.com.invalid";
    EXPECT_TRUE(rad::IsEmailRFC5321(backing.substr(0, 16)));
    EXPECT_FALSE(rad::IsEmailRFC5321(std::string_view{}));
    EXPECT_FALSE(rad::IsEmailRFC5321(std::string_view{"a\0b@example.com", 15}));
    EXPECT_FALSE(rad::IsEmailRFC5321(std::string_view{"a@example.com\0", 14}));
}

TEST(StringLess, OrderingAndHeterogeneousLookup)
{
    const rad::StringLess less;

    EXPECT_TRUE(less("alpha", "beta"));
    EXPECT_FALSE(less("alpha", "alpha"));
    EXPECT_FALSE(less("beta", "alpha"));

    const std::string highBit{static_cast<char>(0x80)};
    const std::string lowBit{static_cast<char>(0x7F)};
    EXPECT_EQ(less(lowBit, highBit), std::string_view{lowBit}.compare(highBit) < 0);
    EXPECT_EQ(less(highBit, lowBit), std::string_view{highBit}.compare(lowBit) < 0);

    std::set<std::string, rad::StringLess> values = {"alpha", "beta"};
    EXPECT_NE(values.find(std::string_view{"alpha"}), values.end());
}

TEST(StringLessCaseInsensitive, OrderingAndHeterogeneousLookup)
{
    const rad::StringLessCaseInsensitive less;

    EXPECT_TRUE(less("alpha", "beta"));
    EXPECT_FALSE(less("alpha", "ALPHA"));
    EXPECT_FALSE(less("ALPHA", "alpha"));
    EXPECT_TRUE(less("\x80", "\xFF"));
    EXPECT_FALSE(less("\xFF", "\x80"));

    std::set<std::string, rad::StringLessCaseInsensitive> values = {"alpha", "beta"};
    EXPECT_NE(values.find(std::string_view{"ALPHA"}), values.end());
}
