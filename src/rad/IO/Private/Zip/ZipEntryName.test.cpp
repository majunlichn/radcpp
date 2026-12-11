#include "ZipEntryName.h"

#include <gtest/gtest.h>

#include <string_view>

using rad::detail::DecodeZipEntryName;
using rad::detail::IsSafeZipEntryName;
using rad::detail::SanitizeZipEntryName;

TEST(ZipEntryName, SanitizesUnsafeNames)
{
    // Safe names are unchanged apart from the directory marker.
    for (const bool windowsRules : {false, true})
    {
        EXPECT_EQ(SanitizeZipEntryName("a/b.txt", windowsRules), "a/b.txt");
        EXPECT_EQ(SanitizeZipEntryName("a/b/", windowsRules), "a/b");
        EXPECT_EQ(SanitizeZipEntryName(".hidden/..data", windowsRules), ".hidden/..data");
    }

    // Segments that could leave the destination are dropped, possibly leaving nothing.
    {
        EXPECT_EQ(SanitizeZipEntryName("../../etc/passwd", false), "etc/passwd");
        EXPECT_EQ(SanitizeZipEntryName("/abs//./x/../y", false), "abs/x/y");
        EXPECT_EQ(SanitizeZipEntryName("a\nb\x7F", false), "a_b_");
        EXPECT_EQ(SanitizeZipEntryName("../", false), "");
        EXPECT_EQ(SanitizeZipEntryName("", false), "");
        EXPECT_EQ(SanitizeZipEntryName("C:/a?.txt", false), "C:/a?.txt");
    }

    // Windows names are rewritten into ones that it stores literally.
    {
        EXPECT_EQ(SanitizeZipEntryName("C:/a?.txt", true), "a_.txt");
        EXPECT_EQ(SanitizeZipEntryName("c:..\\x", true), ".._x");
        EXPECT_EQ(SanitizeZipEntryName("a:b/c<d>|e:f", true), "b/c_d__e_f");
        EXPECT_EQ(SanitizeZipEntryName("dir. /file. .", true), "dir/file");
        EXPECT_EQ(SanitizeZipEntryName("... /x", true), "x");
        EXPECT_EQ(SanitizeZipEntryName("aux/NUL.txt/com1 ", true), "_aux/_NUL.txt/_com1");
    }

    // Whatever remains is safe.
    for (const std::string_view name :
         {"../a", "//x/..", "C:\\..\\con", "a/ . /b.", "lpt1:", "\x01/\x02", "*", ". ."})
    {
        for (const bool windowsRules : {false, true})
        {
            const auto sanitized = SanitizeZipEntryName(name, windowsRules);
            EXPECT_TRUE(sanitized.empty() || IsSafeZipEntryName(sanitized, windowsRules))
                << name << " -> " << sanitized;
        }
    }
}

TEST(ZipEntryName, DecodesStoredNames)
{
    // Valid UTF-8 is kept, whatever the archive claims about its encoding.
    {
        EXPECT_EQ(DecodeZipEntryName("docs/readme.txt"), "docs/readme.txt");
        EXPECT_EQ(DecodeZipEntryName("\xE7\x8C\xAB.txt"), "\xE7\x8C\xAB.txt");
        EXPECT_EQ(DecodeZipEntryName(""), "");
    }

    // Anything else is CP437, including its two- and three-byte code points.
    {
        EXPECT_EQ(DecodeZipEntryName("caf\x82.txt"), "caf\xC3\xA9.txt");
        EXPECT_EQ(DecodeZipEntryName("\x80\xE1\xFF"), "\xC3\x87\xC3\x9F\xC2\xA0");
        EXPECT_EQ(DecodeZipEntryName("\x9E\xB0"), "\xE2\x82\xA7\xE2\x96\x91");
        // One invalid sequence makes the whole name CP437, so no byte is dropped.
        EXPECT_EQ(DecodeZipEntryName("\xC3\xA9\xFF"), "\xE2\x94\x9C\xE2\x8C\x90\xC2\xA0");
        EXPECT_EQ(DecodeZipEntryName("\xED\xA0\x80"), "\xCF\x86\xC3\xA1\xC3\x87");
    }

    // Both separators become '/'.
    {
        EXPECT_EQ(DecodeZipEntryName("a\\b/c\\"), "a/b/c/");
        EXPECT_EQ(DecodeZipEntryName("..\\\x82"), "../\xC3\xA9");
    }
}

TEST(ZipEntryName, AcceptsOnlyRelativePaths)
{
    for (const bool windowsRules : {false, true})
    {
        SCOPED_TRACE(windowsRules);

        // Plain relative paths, optionally marked as a directory.
        for (const std::string_view name :
             {"a", "a/b.txt", "a/b/", ".hidden", "..data", "a...b", "\xE7\x8C\xAB/x y.txt"})
        {
            EXPECT_TRUE(IsSafeZipEntryName(name, windowsRules)) << name;
        }

        // Absolute paths, parent references, and empty or dot segments.
        for (const std::string_view name :
             {"", "/", "/a", "//server/share", "a//b", "a/b//", ".", "..", "./a", "a/.", "../a",
              "a/../b", "a/.."})
        {
            EXPECT_FALSE(IsSafeZipEntryName(name, windowsRules)) << name;
        }

        // Control characters and separators that only some platforms honor.
        for (const std::string_view name :
             {std::string_view("a\0b", 3), std::string_view("a\nb"), std::string_view("a\x7F"),
              std::string_view("a\\b"), std::string_view("..\\a")})
        {
            EXPECT_FALSE(IsSafeZipEntryName(name, windowsRules)) << name;
        }
    }
}

TEST(ZipEntryName, AppliesWindowsFileNameRules)
{
    // Names that Windows rejects or silently maps to another file or a device.
    for (const std::string_view name :
         {"C:/a",   "a:stream", "a/b?.txt", "a<b",         "a|b",
          "a\"b",   "a*",       "a.",       "a /b",        "a/b. ",
          "aux",    "AUX.txt",  "a/Con",    "nul.tar.gz",  "prn .txt",
          "com1",   "COM9.log", "lpt1",     "COM\xC2\xB9", "lpt\xC2\xB3.txt",
          "CONIN$", "conout$"})
    {
        EXPECT_FALSE(IsSafeZipEntryName(name, true)) << name;
        EXPECT_TRUE(IsSafeZipEntryName(name, false)) << name;
    }

    // Names that merely resemble them.
    for (const std::string_view name :
         {"auxiliary", "console.log", "com", "com0", "com10", "lpt", "a.b c", "nul_", "_nul"})
    {
        EXPECT_TRUE(IsSafeZipEntryName(name, true)) << name;
    }
}
