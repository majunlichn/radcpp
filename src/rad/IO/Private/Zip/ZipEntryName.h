#pragma once

#include <string>
#include <string_view>

namespace rad::detail
{

// Strict UTF-8: rejects overlong forms, surrogates, and values above U+10FFFF.
[[nodiscard]] bool IsValidUtf8(std::string_view text) noexcept;

// Converts stored name bytes to UTF-8 with '/' separators. Archives do not reliably flag
// their encoding, so valid UTF-8 is kept and anything else is decoded as CP437.
[[nodiscard]] std::string DecodeZipEntryName(std::string_view storedName);

// True for a relative path of non-empty '/'-separated segments other than "." and "..",
// without '\' or control characters. One trailing '/' marks a directory. With windowsRules,
// each segment must also be a file name that Windows accepts without reinterpreting it.
[[nodiscard]] bool IsSafeZipEntryName(std::string_view name, bool windowsRules) noexcept;

// Rewrites a name into a safe one without a trailing '/', or returns an empty string if
// nothing remains. Empty, "." and ".." segments are dropped and control characters become
// '_'. With windowsRules, a leading drive is dropped, characters that Windows forbids become
// '_', trailing dots and spaces are removed, and device names get a '_' prefix.
[[nodiscard]] std::string SanitizeZipEntryName(std::string_view name, bool windowsRules);

} // namespace rad::detail
