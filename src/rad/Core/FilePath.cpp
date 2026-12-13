#include <rad/Core/FilePath.h>

#include <rad/Core/Platform.h>
#include <rad/Core/Unicode.h>

#include <boost/locale/encoding_utf.hpp>

namespace rad
{

FilePath MakeFilePath(std::string_view utf8Path)
{
#if defined(RAD_OS_WINDOWS)
    return FilePath{Utf8ToWide(utf8Path)};
#else
    return FilePath{utf8Path};
#endif
}

std::string ToUtf8(const FilePath& path)
{
    const auto& native = path.native();
#if !defined(RAD_OS_WINDOWS)
    // POSIX paths are byte strings, so the bytes must be validated rather than assumed to
    // be UTF-8. A valid native string can be copied directly into the result.
    if (IsValidUtf8(native))
    {
        return native;
    }
#endif
    return boost::locale::conv::utf_to_utf<char>(
        native.data(), native.data() + native.size(), boost::locale::conv::stop);
}

} // namespace rad
