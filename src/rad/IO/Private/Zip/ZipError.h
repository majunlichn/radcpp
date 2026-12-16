#pragma once

#include <rad/IO/Zip.h>

namespace rad::detail
{

// Diagnostics are best effort: never replace the underlying failure with an allocation error.
[[nodiscard]] ZipError MakeZipError(
    std::error_code code, std::string_view name = {}, const FilePath& path = {}) noexcept;

} // namespace rad::detail
