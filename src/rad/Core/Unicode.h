#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace rad
{

enum class Utf8DecodeError
{
    InvalidSequence = 1,
    IncompleteSequence,
};

[[nodiscard]] std::error_code make_error_code(Utf8DecodeError error) noexcept;

class Utf8Decoder
{
public:
    explicit Utf8Decoder(std::string_view value) noexcept;
    explicit Utf8Decoder(std::u8string_view value) noexcept;

    // Returns nullopt at end of input or after an error. Inspect Error() to distinguish them.
    [[nodiscard]] std::optional<char32_t> NextCodePoint() noexcept;
    [[nodiscard]] std::error_code Error() const noexcept;
    // Byte offset of the next sequence, or the failed sequence after an error.
    [[nodiscard]] std::size_t Position() const noexcept;

private:
    std::string_view m_value;
    std::size_t m_position = 0;
    std::error_code m_error;
};

// Rejects overlong forms, surrogates, and values above U+10FFFF.
[[nodiscard]] bool IsValidUtf8(std::string_view text) noexcept;

#if RAD_ENABLE_ICU
// Unicode case operations use the fixed en_US.UTF-8 ICU locale, independent of the process locale.
// They support full mappings that may change the number of code points and bytes, and throw
// std::invalid_argument for invalid UTF-8.
[[nodiscard]] std::string Utf8Upper(std::string_view value);
[[nodiscard]] std::string Utf8Lower(std::string_view value);
[[nodiscard]] std::string Utf8CaseFold(std::string_view value);

// Uses Unicode case folding without Unicode normalization. Throws std::invalid_argument for invalid
// UTF-8.
[[nodiscard]] bool Utf8CaseEqual(std::string_view lhs, std::string_view rhs);
#endif

[[nodiscard]] std::u16string Utf8ToUtf16(std::string_view value);
[[nodiscard]] std::u16string Utf8ToUtf16(std::u8string_view value);
[[nodiscard]] std::string Utf16ToUtf8(std::u16string_view value);
[[nodiscard]] std::u8string Utf16ToUtf8Char8(std::u16string_view value);

[[nodiscard]] std::u32string Utf8ToUtf32(std::string_view value);
[[nodiscard]] std::u32string Utf8ToUtf32(std::u8string_view value);
[[nodiscard]] std::string Utf32ToUtf8(std::u32string_view value);
[[nodiscard]] std::u8string Utf32ToUtf8Char8(std::u32string_view value);

[[nodiscard]] std::u32string Utf16ToUtf32(std::u16string_view value);
[[nodiscard]] std::u16string Utf32ToUtf16(std::u32string_view value);

[[nodiscard]] std::wstring Utf8ToWide(std::string_view value);
[[nodiscard]] std::wstring Utf8ToWide(std::u8string_view value);
[[nodiscard]] std::string WideToUtf8(std::wstring_view value);
[[nodiscard]] std::u8string WideToUtf8Char8(std::wstring_view value);

[[nodiscard]] std::wstring Utf16ToWide(std::u16string_view value);
[[nodiscard]] std::u16string WideToUtf16(std::wstring_view value);

[[nodiscard]] std::wstring Utf32ToWide(std::u32string_view value);
[[nodiscard]] std::u32string WideToUtf32(std::wstring_view value);

} // namespace rad

template <>
struct std::is_error_code_enum<rad::Utf8DecodeError> : std::true_type
{
};
