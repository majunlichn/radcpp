#include <rad/Core/Unicode.h>

#include <boost/locale/encoding_utf.hpp>
#if RAD_ENABLE_ICU
#include <boost/locale/conversion.hpp>
#include <boost/locale/generator.hpp>
#include <boost/locale/localization_backend.hpp>

#include <unicode/ustring.h>

#include <array>
#include <cstdint>
#include <locale>
#include <optional>
#include <stdexcept>
#endif

#include <string>
#include <string_view>

namespace rad
{
namespace
{

#if RAD_ENABLE_ICU
const std::locale& Utf8Locale()
{
    static const std::locale locale = []
    {
        auto backendManager = boost::locale::localization_backend_manager::global();
        backendManager.select("icu", boost::locale::category_t::convert);
        boost::locale::generator generator{backendManager};
        generator.categories(boost::locale::category_t::convert);
        generator.characters(boost::locale::char_facet_t::char_f);
        return generator("en_US.UTF-8");
    }();
    return locale;
}

void ValidateUtf8(std::string_view value)
{
    if (!IsValidUtf8(value))
    {
        throw std::invalid_argument{"value is not valid UTF-8"};
    }
}

class Utf8CaseFoldCursor
{
public:
    explicit Utf8CaseFoldCursor(std::string_view value) : m_decoder{value}
    {
    }

    [[nodiscard]] std::optional<UChar> Next()
    {
        if (m_foldedPosition == m_foldedLength)
        {
            const auto decoded = m_decoder.NextCodePoint();
            if (!decoded.has_value())
            {
                if (m_decoder.Error())
                {
                    throw std::runtime_error{"invalid UTF-8 in case-folding cursor"};
                }
                return std::nullopt;
            }

            std::array<UChar, 2> source{};
            std::int32_t sourceLength = 1;
            if (*decoded <= 0xFFFF)
            {
                source[0] = static_cast<UChar>(*decoded);
            }
            else
            {
                const auto supplementary = static_cast<std::uint32_t>(*decoded) - 0x10000;
                source[0] = static_cast<UChar>(0xD800 + (supplementary >> 10));
                source[1] = static_cast<UChar>(0xDC00 + (supplementary & 0x3FF));
                sourceLength = 2;
            }

            UErrorCode error = U_ZERO_ERROR;
            m_foldedLength = u_strFoldCase(
                m_folded.data(),
                static_cast<std::int32_t>(m_folded.size()),
                source.data(),
                sourceLength,
                0,
                &error);
            if (U_FAILURE(error))
            {
                throw std::runtime_error{"ICU failed to fold a Unicode code point"};
            }
            m_foldedPosition = 0;
        }

        return m_folded[m_foldedPosition++];
    }

private:
    Utf8Decoder m_decoder;
    std::array<UChar, 16> m_folded{};
    std::int32_t m_foldedLength = 0;
    std::int32_t m_foldedPosition = 0;
};
#endif

template <typename ToChar, typename FromChar>
std::basic_string<ToChar> UtfToUtf(std::basic_string_view<FromChar> value)
{
    if (value.empty())
    {
        return {};
    }

    return boost::locale::conv::utf_to_utf<ToChar>(value.data(), value.data() + value.size());
}

} // namespace

namespace
{

class Utf8DecodeErrorCategory final : public std::error_category
{
public:
    [[nodiscard]] const char* name() const noexcept override
    {
        return "utf8-decode";
    }

    [[nodiscard]] std::string message(int error) const override
    {
        switch (static_cast<Utf8DecodeError>(error))
        {
        case Utf8DecodeError::InvalidSequence:
            return "invalid UTF-8 sequence";
        case Utf8DecodeError::IncompleteSequence:
            return "incomplete UTF-8 sequence";
        }
        return "unknown UTF-8 decode error";
    }
};

const Utf8DecodeErrorCategory& GetUtf8DecodeErrorCategory() noexcept
{
    static const Utf8DecodeErrorCategory category;
    return category;
}

} // namespace

std::error_code make_error_code(Utf8DecodeError error) noexcept
{
    return {static_cast<int>(error), GetUtf8DecodeErrorCategory()};
}

Utf8Decoder::Utf8Decoder(std::string_view value) noexcept : m_value{value}
{
}

Utf8Decoder::Utf8Decoder(std::u8string_view value) noexcept
{
    if (!value.empty())
    {
        m_value = std::string_view{reinterpret_cast<const char*>(value.data()), value.size()};
    }
}

std::optional<char32_t> Utf8Decoder::NextCodePoint() noexcept
{
    if (m_error || m_position == m_value.size())
    {
        return std::nullopt;
    }

    const auto remaining = m_value.substr(m_position);
    const auto first = static_cast<unsigned char>(remaining.front());
    if (first <= 0x7F)
    {
        ++m_position;
        return static_cast<char32_t>(first);
    }

    std::size_t byteCount = 0;
    char32_t codePoint = 0;
    char32_t minimum = 0;
    if (first >= 0xC2 && first <= 0xDF)
    {
        byteCount = 2;
        codePoint = first & 0x1F;
        minimum = 0x80;
    }
    else if (first >= 0xE0 && first <= 0xEF)
    {
        byteCount = 3;
        codePoint = first & 0x0F;
        minimum = 0x800;
    }
    else if (first >= 0xF0 && first <= 0xF4)
    {
        byteCount = 4;
        codePoint = first & 0x07;
        minimum = 0x10000;
    }
    else
    {
        m_error = make_error_code(Utf8DecodeError::InvalidSequence);
        return std::nullopt;
    }

    for (std::size_t index = 1; index < byteCount && index < remaining.size(); ++index)
    {
        const auto continuation = static_cast<unsigned char>(remaining[index]);
        if ((continuation & 0xC0) != 0x80)
        {
            m_error = make_error_code(Utf8DecodeError::InvalidSequence);
            return std::nullopt;
        }
        codePoint = (codePoint << 6) | (continuation & 0x3F);
    }

    if (remaining.size() < byteCount)
    {
        m_error = make_error_code(Utf8DecodeError::IncompleteSequence);
        return std::nullopt;
    }
    if (codePoint < minimum || (codePoint >= 0xD800 && codePoint <= 0xDFFF) ||
        codePoint > 0x10FFFF)
    {
        m_error = make_error_code(Utf8DecodeError::InvalidSequence);
        return std::nullopt;
    }

    m_position += byteCount;
    return codePoint;
}

std::error_code Utf8Decoder::Error() const noexcept
{
    return m_error;
}

std::size_t Utf8Decoder::Position() const noexcept
{
    return m_position;
}

bool IsValidUtf8(std::string_view text) noexcept
{
    Utf8Decoder decoder{text};
    while (decoder.NextCodePoint().has_value())
    {
    }
    return !decoder.Error();
}

#if RAD_ENABLE_ICU
std::string Utf8Upper(std::string_view value)
{
    ValidateUtf8(value);
    if (value.empty())
    {
        return {};
    }
    return boost::locale::to_upper(value.data(), value.data() + value.size(), Utf8Locale());
}

std::string Utf8Lower(std::string_view value)
{
    ValidateUtf8(value);
    if (value.empty())
    {
        return {};
    }
    return boost::locale::to_lower(value.data(), value.data() + value.size(), Utf8Locale());
}

std::string Utf8CaseFold(std::string_view value)
{
    ValidateUtf8(value);
    if (value.empty())
    {
        return {};
    }
    return boost::locale::fold_case(value.data(), value.data() + value.size(), Utf8Locale());
}

bool Utf8CaseEqual(std::string_view lhs, std::string_view rhs)
{
    ValidateUtf8(lhs);
    ValidateUtf8(rhs);
    if (lhs == rhs)
    {
        return true;
    }
    if (lhs.empty() || rhs.empty())
    {
        return false;
    }

    Utf8CaseFoldCursor lhsCursor{lhs};
    Utf8CaseFoldCursor rhsCursor{rhs};
    while (true)
    {
        const auto lhsCodeUnit = lhsCursor.Next();
        const auto rhsCodeUnit = rhsCursor.Next();
        if (lhsCodeUnit != rhsCodeUnit)
        {
            return false;
        }
        if (!lhsCodeUnit.has_value())
        {
            return true;
        }
    }
}
#endif

std::u16string Utf8ToUtf16(std::string_view value)
{
    return UtfToUtf<char16_t>(value);
}

std::u16string Utf8ToUtf16(std::u8string_view value)
{
    return UtfToUtf<char16_t>(value);
}

std::string Utf16ToUtf8(std::u16string_view value)
{
    return UtfToUtf<char>(value);
}

std::u8string Utf16ToUtf8Char8(std::u16string_view value)
{
    return UtfToUtf<char8_t>(value);
}

std::u32string Utf8ToUtf32(std::string_view value)
{
    return UtfToUtf<char32_t>(value);
}

std::u32string Utf8ToUtf32(std::u8string_view value)
{
    return UtfToUtf<char32_t>(value);
}

std::string Utf32ToUtf8(std::u32string_view value)
{
    return UtfToUtf<char>(value);
}

std::u8string Utf32ToUtf8Char8(std::u32string_view value)
{
    return UtfToUtf<char8_t>(value);
}

std::u32string Utf16ToUtf32(std::u16string_view value)
{
    return UtfToUtf<char32_t>(value);
}

std::u16string Utf32ToUtf16(std::u32string_view value)
{
    return UtfToUtf<char16_t>(value);
}

std::wstring Utf8ToWide(std::string_view value)
{
    return UtfToUtf<wchar_t>(value);
}

std::wstring Utf8ToWide(std::u8string_view value)
{
    return UtfToUtf<wchar_t>(value);
}

std::string WideToUtf8(std::wstring_view value)
{
    return UtfToUtf<char>(value);
}

std::u8string WideToUtf8Char8(std::wstring_view value)
{
    return UtfToUtf<char8_t>(value);
}

std::wstring Utf16ToWide(std::u16string_view value)
{
    return UtfToUtf<wchar_t>(value);
}

std::u16string WideToUtf16(std::wstring_view value)
{
    return UtfToUtf<char16_t>(value);
}

std::wstring Utf32ToWide(std::u32string_view value)
{
    return UtfToUtf<wchar_t>(value);
}

std::u32string WideToUtf32(std::wstring_view value)
{
    return UtfToUtf<char32_t>(value);
}

} // namespace rad
