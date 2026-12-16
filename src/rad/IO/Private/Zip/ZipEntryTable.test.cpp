#include "ZipEntryTable.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>

using rad::ZipWriteMode;
using rad::detail::ZipEntryTable;

TEST(ZipEntryTable, TracksDirectoryLifetime)
{
    ZipEntryTable table(ZipWriteMode::Create);

    // Materializing an implied directory keeps its descendants.
    {
        ASSERT_TRUE(table.Reserve("a/b/c", false));
        EXPECT_FALSE(table.Contains("a/b"));
        ASSERT_TRUE(table.Reserve("a/b", true).value());
        EXPECT_TRUE(table.Contains("a/b/"));
        EXPECT_FALSE(table.Reserve("a/b", true).value());
    }

    // Explicit directories survive their last child; implied parents do not.
    {
        ASSERT_TRUE(table.Remove("a/b/c"));
        EXPECT_TRUE(table.Contains("a/b"));
        ASSERT_TRUE(table.Remove("a/b/"));
        ASSERT_TRUE(table.Reserve("a", false));
        EXPECT_FALSE(table.Contains("a/"));
    }
}

TEST(ZipEntryTable, MergesOriginalAndStagedRecords)
{
    ZipEntryTable table(ZipWriteMode::Update);
    std::array<rad::ZipEntry, 2> original{};
    original[0].name = "first";
    original[1].name = "second";
    for (auto& entry : original)
    {
        entry.compression = rad::ZipCompression::Store;
    }
    ASSERT_TRUE(table.Load(original));
    EXPECT_FALSE(table.Changed());

    // Deleting original records alone needs no staging pass.
    {
        ASSERT_TRUE(table.Remove("second"));
        EXPECT_TRUE(table.Changed());
        EXPECT_FALSE(table.NeedsRebuild());
    }

    // Re-adding appends a slot, but repeated replacements retain the first slot.
    {
        ASSERT_TRUE(table.Reserve("second", false));
        ASSERT_TRUE(table.Reserve("first", false, true));
        ASSERT_TRUE(table.Reserve("first", false, true));
        const std::array<std::size_t, 3> expected{4, ZipEntryTable::Removed, 2};
        EXPECT_TRUE(std::ranges::equal(table.Order(), expected));
        EXPECT_TRUE(table.NeedsRebuild());
    }
}

TEST(ZipEntryTable, AppendsWithoutReordering)
{
    ZipEntryTable table(ZipWriteMode::Append);
    ASSERT_TRUE(table.Reserve("dir/file", false));
    EXPECT_TRUE(table.Changed());
    EXPECT_TRUE(table.Order().empty());
    EXPECT_FALSE(table.NeedsRebuild());
    const auto conflict = table.Reserve("dir", false);
    ASSERT_FALSE(conflict);
    EXPECT_EQ(conflict.error(), rad::ZipErrc::DuplicateEntry);
}
