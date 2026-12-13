#include <rad/Core/FilePath.h>

#include <rad/Core/Platform.h>

#include <boost/locale/encoding_utf.hpp>
#include <gtest/gtest.h>

#include <string>

namespace rad
{

TEST(FilePath, ConvertsToUtf8)
{
    const FilePath path = MakeFilePath("file-\xE4\xB8\xAD.txt");
    EXPECT_EQ(ToUtf8(path), "file-\xE4\xB8\xAD.txt");
}

TEST(FilePath, RejectsInvalidNativeText)
{
#if defined(RAD_OS_WINDOWS)
    const FilePath path{std::wstring{static_cast<wchar_t>(0xD800)}};
#else
    const FilePath path{std::string{"\xFF"}};
#endif
    EXPECT_THROW(
        static_cast<void>(ToUtf8(path)), boost::locale::conv::conversion_error);
}

} // namespace rad
