#pragma once

#include <rad/Core/Range.h>
#include <rad/Core/Span.h>

#include <algorithm>
#include <cstddef>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

namespace rad
{

// Non-owning view of a NUL-terminated string. The source must outlive the view and
// remain terminated at data()[size()]. A C string must be non-null; std::string retains
// its full size even with embedded NULs. Removing a prefix preserves termination.
class [[nodiscard]] cstring_view
{
public:
    constexpr cstring_view() noexcept = default;
    constexpr cstring_view(const char* text) noexcept : m_text(text) {}
    cstring_view(std::nullptr_t) = delete;
    cstring_view(const std::string& text) noexcept : m_text(text) {}

    [[nodiscard]] constexpr const char* c_str() const noexcept { return m_text.data(); }
    [[nodiscard]] constexpr const char* data() const noexcept { return m_text.data(); }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return m_text.size(); }
    [[nodiscard]] constexpr bool empty() const noexcept { return m_text.empty(); }
    [[nodiscard]] constexpr operator std::string_view() const noexcept { return m_text; }

    constexpr void remove_prefix(std::size_t count) noexcept { m_text.remove_prefix(count); }

    [[nodiscard]] friend constexpr bool operator==(cstring_view, cstring_view) noexcept = default;

private:
    std::string_view m_text = "";
}; // class cstring_view

enum class HexCase
{
    Lower,
    Upper,
};

// Character classifiers and converters use deterministic ASCII byte semantics.
[[nodiscard]] constexpr bool IsAsciiSpace(char value) noexcept
{
    return value == ' ' || (value >= '\t' && value <= '\r');
}

[[nodiscard]] constexpr bool IsAsciiDigit(char value) noexcept
{
    return value >= '0' && value <= '9';
}

[[nodiscard]] constexpr bool IsAsciiAlpha(char value) noexcept
{
    return (value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z');
}

[[nodiscard]] constexpr bool IsAsciiAlnum(char value) noexcept
{
    return IsAsciiAlpha(value) || IsAsciiDigit(value);
}

[[nodiscard]] constexpr char ToAsciiLower(char value) noexcept
{
    return (value >= 'A' && value <= 'Z') ? static_cast<char>(value + ('a' - 'A')) : value;
}

[[nodiscard]] constexpr char ToAsciiUpper(char value) noexcept
{
    return (value >= 'a' && value <= 'z') ? static_cast<char>(value - ('a' - 'A')) : value;
}

[[nodiscard]] std::vector<std::string> StrSplit(
    std::string_view value, std::string_view delimiters, bool skipEmpty = false);

// Borrows str[start:end] in bytes. Negative indices count from the end; bounds are clipped.
// The source storage must outlive the view.
[[nodiscard]] constexpr std::string_view StrSliceView(
    std::string_view str, std::ptrdiff_t start = 0,
    std::ptrdiff_t end = std::numeric_limits<std::ptrdiff_t>::max()) noexcept
{
    const auto count = detail::NormalizeSlice(std::ssize(str), start, end, 1);
    return str.substr(static_cast<std::size_t>(start), static_cast<std::size_t>(count));
}

// Counts non-overlapping matches in the same byte range as StrSliceView. An empty sub
// matches every boundary unless start is past the string or the range is reversed.
[[nodiscard]] std::size_t StrCount(
    std::string_view str, char ch, std::ptrdiff_t start = 0,
    std::ptrdiff_t end = std::numeric_limits<std::ptrdiff_t>::max()) noexcept;
[[nodiscard]] std::size_t StrCount(
    std::string_view str, std::string_view sub, std::ptrdiff_t start = 0,
    std::ptrdiff_t end = std::numeric_limits<std::ptrdiff_t>::max()) noexcept;

[[nodiscard]] std::string StrReplaceAll(
    std::string_view value, std::string_view search, std::string_view replacement);
[[nodiscard]] bool StrEqual(std::string_view lhs, std::string_view rhs) noexcept;

// Compares strings case-insensitively for ASCII letters only. Other bytes are compared unchanged.
[[nodiscard]] bool StrCaseEqual(std::string_view lhs, std::string_view rhs) noexcept;
[[nodiscard]] int StrCmp(std::string_view lhs, std::string_view rhs) noexcept;

// Compares strings case-insensitively for ASCII letters only. Other bytes are compared unchanged.
[[nodiscard]] int StrCaseCmp(std::string_view lhs, std::string_view rhs) noexcept;

// Converts ASCII letters only and leaves other bytes unchanged.
[[nodiscard]] std::string StrUpper(std::string_view value);

// Converts ASCII letters only and leaves other bytes unchanged.
[[nodiscard]] std::string StrLower(std::string_view value);

// Removes ASCII whitespace: space, tab, newline, vertical tab, form feed, and carriage return.
[[nodiscard]] std::string StrTrim(std::string_view value);
[[nodiscard]] std::string ToHexString(
    Span<const std::byte> bytes, HexCase letterCase = HexCase::Lower);

// Accepts "1"/"true"/"on" and "0"/"false"/"off" after ASCII case conversion and trimming.
[[nodiscard]] std::optional<bool> StrToBool(std::string_view value);

// Validates the ASCII preferred host-name syntax in RFC 1035 section 2.3.1; no DNS lookup.
// Each label starts with a letter, ends with a letter/digit, and contains only letters/digits/'-'.
// Both validators accept single-label names and one trailing root dot, but not the root alone.
// Limits: 63 octets per label, 253 total excluding the root dot (255 in DNS wire format).
// Punycode is accepted as ASCII syntax only; neither validator performs IDNA validation.
[[nodiscard]] bool IsDomainRFC1035(std::string_view value) noexcept;

// RFC 1123 section 2.1: also permits digit-leading labels; the final label must contain a letter.
[[nodiscard]] bool IsDomainRFC1123(std::string_view value) noexcept;

// Validates an ASCII RFC 5321 Mailbox, not a display name or SMTP path; no DNS lookup.
// Supports quoted local parts and IPv4/IPv6 literals (including single-group IPv6 compression).
// Limits: 64 wire octets for the local part, 63 per domain label, 254 for the whole mailbox.
[[nodiscard]] bool IsEmailRFC5321(std::string_view value) noexcept;

template <std::ranges::input_range R, typename Proj = std::identity>
[[nodiscard]] std::string RangeToString(R&& range, std::string_view sep = ", ", Proj proj = {})
{
    std::string str;
    if constexpr (std::ranges::sized_range<R>)
    {
        str.reserve(std::ranges::size(range) * (8 + sep.size()));
    }

    auto it = std::ranges::begin(range);
    const auto end = std::ranges::end(range);
    if (it == end)
    {
        return {};
    }

    auto strInserter = std::back_inserter(str);
    std::format_to(strInserter, "{}", std::invoke(proj, *it));
    ++it;
    for (; it != end; ++it)
    {
        str += sep;
        std::format_to(strInserter, "{}", std::invoke(proj, *it));
    }
    return str;
}

struct StringLess
{
    using is_transparent = void;

    bool operator()(std::string_view left, std::string_view right) const
    {
        return left.compare(right) < 0;
    }
};

struct StringLessCaseInsensitive
{
    using is_transparent = void;

    bool operator()(std::string_view left, std::string_view right) const
    {
        return StrCaseCmp(left, right) < 0;
    }
};

} // namespace rad
