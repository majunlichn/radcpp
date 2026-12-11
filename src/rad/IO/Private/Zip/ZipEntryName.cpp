#include "ZipEntryName.h"

#include <boost/locale/utf.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace rad::detail
{
namespace
{

// CP437 code points for bytes 0x80 through 0xFF.
constexpr std::array<char16_t, 128> Cp437HighCodePoints = {
    0x00C7, 0x00FC, 0x00E9, 0x00E2, 0x00E4, 0x00E0, 0x00E5, 0x00E7, 0x00EA, 0x00EB, 0x00E8, 0x00EF,
    0x00EE, 0x00EC, 0x00C4, 0x00C5, 0x00C9, 0x00E6, 0x00C6, 0x00F4, 0x00F6, 0x00F2, 0x00FB, 0x00F9,
    0x00FF, 0x00D6, 0x00DC, 0x00A2, 0x00A3, 0x00A5, 0x20A7, 0x0192, 0x00E1, 0x00ED, 0x00F3, 0x00FA,
    0x00F1, 0x00D1, 0x00AA, 0x00BA, 0x00BF, 0x2310, 0x00AC, 0x00BD, 0x00BC, 0x00A1, 0x00AB, 0x00BB,
    0x2591, 0x2592, 0x2593, 0x2502, 0x2524, 0x2561, 0x2562, 0x2556, 0x2555, 0x2563, 0x2551, 0x2557,
    0x255D, 0x255C, 0x255B, 0x2510, 0x2514, 0x2534, 0x252C, 0x251C, 0x2500, 0x253C, 0x255E, 0x255F,
    0x255A, 0x2554, 0x2569, 0x2566, 0x2560, 0x2550, 0x256C, 0x2567, 0x2568, 0x2564, 0x2565, 0x2559,
    0x2558, 0x2552, 0x2553, 0x256B, 0x256A, 0x2518, 0x250C, 0x2588, 0x2584, 0x258C, 0x2590, 0x2580,
    0x03B1, 0x00DF, 0x0393, 0x03C0, 0x03A3, 0x03C3, 0x00B5, 0x03C4, 0x03A6, 0x0398, 0x03A9, 0x03B4,
    0x221E, 0x03C6, 0x03B5, 0x2229, 0x2261, 0x00B1, 0x2265, 0x2264, 0x2320, 0x2321, 0x00F7, 0x2248,
    0x00B0, 0x2219, 0x00B7, 0x221A, 0x207F, 0x00B2, 0x25A0, 0x00A0,
};

[[nodiscard]] constexpr char ToAsciiUpper(char value) noexcept
{
    return value >= 'a' && value <= 'z' ? static_cast<char>(value - 'a' + 'A') : value;
}

[[nodiscard]] bool EqualsIgnoreAsciiCase(std::string_view text, std::string_view upper) noexcept
{
    return std::ranges::equal(
        text, upper, [](char left, char right) { return ToAsciiUpper(left) == right; });
}

[[nodiscard]] bool IsWindowsDeviceName(std::string_view segment) noexcept
{
    // Windows ignores an extension and trailing spaces when it matches device names.
    auto stem = segment.substr(0, segment.find('.'));
    while (stem.ends_with(' '))
    {
        stem.remove_suffix(1);
    }
    for (const std::string_view device : {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"})
    {
        if (EqualsIgnoreAsciiCase(stem, device))
        {
            return true;
        }
    }
    if (stem.size() < 4 || (!EqualsIgnoreAsciiCase(stem.substr(0, 3), "COM") &&
                            !EqualsIgnoreAsciiCase(stem.substr(0, 3), "LPT")))
    {
        return false;
    }
    // Ports 1 through 9, including the superscript digits that Windows also accepts.
    const auto port = stem.substr(3);
    return (port.size() == 1 && port[0] >= '1' && port[0] <= '9') || port == "\xC2\xB9" ||
           port == "\xC2\xB2" || port == "\xC2\xB3";
}

[[nodiscard]] bool IsSafeSegment(std::string_view segment, bool windowsRules) noexcept
{
    if (segment.empty() || segment == "." || segment == "..")
    {
        return false;
    }
    if (!windowsRules)
    {
        return true;
    }
    return segment.find_first_of("<>:\"|?*") == std::string_view::npos && !segment.ends_with('.') &&
           !segment.ends_with(' ') && !IsWindowsDeviceName(segment);
}

} // namespace

bool IsValidUtf8(std::string_view text) noexcept
{
    using namespace boost::locale::utf;
    auto it = text.begin();
    while (it != text.end())
    {
        const auto value = utf_traits<char>::decode(it, text.end());
        if (value == illegal || value == incomplete)
        {
            return false;
        }
    }
    return true;
}

std::string DecodeZipEntryName(std::string_view storedName)
{
    std::string name;
    if (IsValidUtf8(storedName))
    {
        name = storedName;
    }
    else
    {
        name.reserve(storedName.size() * 3);
        for (const char stored : storedName)
        {
            const auto byte = static_cast<unsigned char>(stored);
            if (byte < 0x80)
            {
                name.push_back(stored);
                continue;
            }
            // Every high code point needs two or three UTF-8 bytes.
            const char16_t value = Cp437HighCodePoints[byte - 0x80];
            if (value < 0x800)
            {
                name.push_back(static_cast<char>(0xC0 | (value >> 6)));
            }
            else
            {
                name.push_back(static_cast<char>(0xE0 | (value >> 12)));
                name.push_back(static_cast<char>(0x80 | ((value >> 6) & 0x3F)));
            }
            name.push_back(static_cast<char>(0x80 | (value & 0x3F)));
        }
    }
    std::ranges::replace(name, '\\', '/');
    return name;
}

bool IsSafeZipEntryName(std::string_view name, bool windowsRules) noexcept
{
    if (name.ends_with('/'))
    {
        name.remove_suffix(1);
    }
    const bool hasForbiddenCharacter = std::ranges::any_of(
        name,
        [](char value)
        {
            const auto byte = static_cast<unsigned char>(value);
            return byte < 0x20 || byte == 0x7F || value == '\\';
        });
    if (hasForbiddenCharacter)
    {
        return false;
    }
    // An empty name, a leading '/', and a repeated '/' all produce an empty segment.
    while (true)
    {
        const auto separator = name.find('/');
        if (!IsSafeSegment(name.substr(0, separator), windowsRules))
        {
            return false;
        }
        if (separator == std::string_view::npos)
        {
            return true;
        }
        name.remove_prefix(separator + 1);
    }
}

std::string SanitizeZipEntryName(std::string_view name, bool windowsRules)
{
    constexpr std::string_view windowsForbidden = "<>:\"|?*";
    if (windowsRules && name.size() >= 2 && name[1] == ':' && ToAsciiUpper(name[0]) >= 'A' &&
        ToAsciiUpper(name[0]) <= 'Z')
    {
        name.remove_prefix(2);
    }

    std::string result;
    result.reserve(name.size());
    while (!name.empty())
    {
        const auto separator = name.find('/');
        std::string segment(name.substr(0, separator));
        name.remove_prefix(separator == std::string_view::npos ? name.size() : separator + 1);

        for (char& value : segment)
        {
            const auto byte = static_cast<unsigned char>(value);
            if (byte < 0x20 || byte == 0x7F || value == '\\' ||
                (windowsRules && windowsForbidden.find(value) != std::string_view::npos))
            {
                value = '_';
            }
        }
        if (windowsRules)
        {
            while (segment.ends_with('.') || segment.ends_with(' '))
            {
                segment.pop_back();
            }
            if (IsWindowsDeviceName(segment))
            {
                segment.insert(segment.begin(), '_');
            }
        }
        if (segment.empty() || segment == "." || segment == "..")
        {
            continue;
        }
        if (!result.empty())
        {
            result.push_back('/');
        }
        result += segment;
    }
    return result;
}

} // namespace rad::detail
