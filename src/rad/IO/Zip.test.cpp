#include <rad/IO/Zip.h>

#include <rad/Core/Crc.h>
#include <rad/Core/Platform.h>
#include <rad/Core/String.h>
#include <rad/IO/File.h>
#include <rad/System/OS.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{

using rad::ZipErrc;
using rad::ZipWriteMode;
using Bytes = std::vector<std::byte>;
using EntryList = std::initializer_list<std::pair<std::string_view, std::string_view>>;

// Field offsets within a central directory header.
constexpr std::size_t CentralVersionMadeBy = 4;
constexpr std::size_t CentralFlags = 8;
constexpr std::size_t CentralMethod = 10;
constexpr std::size_t CentralCrc = 16;
constexpr std::size_t CentralCompressedSize = 20;
constexpr std::size_t CentralUncompressedSize = 24;
constexpr std::size_t CentralExternalAttributes = 38;
constexpr std::size_t CentralName = 46;

struct TestDirectory
{
    rad::FilePath path = "rad-zip-test-" + rad::ToHexString(rad::os::urandom(16));
    bool created = std::filesystem::create_directory(path);

    ~TestDirectory()
    {
        if (created)
        {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    }
};

template <typename T, typename Error>
void ExpectError(const rad::ZipResult<T>& result, Error expected)
{
    ASSERT_FALSE(result);
    EXPECT_TRUE(result.error() == expected) << rad::FormatZipError(result.error());
}

[[nodiscard]] std::span<const std::byte> AsBytes(std::string_view text)
{
    return std::as_bytes(std::span(text));
}

// Repetitive enough to deflate well, without being a single run.
[[nodiscard]] std::string CompressibleText(std::size_t size)
{
    std::string text(size, '\0');
    for (std::size_t index = 0; index < size; ++index)
    {
        text[index] = static_cast<char>('a' + (index * index / 7) % 23);
    }
    return text;
}

[[nodiscard]] std::string RandomText(std::size_t size)
{
    std::mt19937 random(12345);
    std::string text(size, '\0');
    for (auto& value : text)
    {
        value = static_cast<char>(random());
    }
    return text;
}

void WriteFile(const rad::FilePath& path, std::string_view content)
{
    std::filesystem::create_directories(path.parent_path());
    ASSERT_TRUE(rad::File::WriteText(path, content)) << path;
}

[[nodiscard]] std::string ReadFile(const rad::FilePath& path)
{
    const auto text = rad::File::ReadAllText(path);
    EXPECT_TRUE(text) << path;
    return text ? text.value() : std::string();
}

// Relative '/'-separated paths mapped to file contents; directories end with '/'.
[[nodiscard]] std::map<std::string, std::string> ReadTree(const rad::FilePath& root)
{
    std::map<std::string, std::string> tree;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
    {
        const auto relative = entry.path().lexically_relative(root).generic_u8string();
        std::string name(relative.begin(), relative.end());
        if (entry.is_directory())
        {
            tree.emplace(name + '/', std::string());
        }
        else
        {
            tree.emplace(std::move(name), ReadFile(entry.path()));
        }
    }
    return tree;
}

[[nodiscard]] std::vector<std::string> EntryNames(const rad::ZipReader& reader)
{
    std::vector<std::string> names;
    for (const auto& entry : reader.Entries())
    {
        names.push_back(entry.name);
    }
    return names;
}

// Moves a file's modification time into the past, keeping a fraction of a second, and
// returns the whole second that an archive should record for it.
[[nodiscard]] rad::FileTime AgeFile(const rad::FilePath& path)
{
    using namespace std::chrono;
    const auto time = floor<seconds>(std::filesystem::last_write_time(path)) - hours(36);
    std::filesystem::last_write_time(path, time + milliseconds(700));
    return time;
}

// Writes an archive of text entries and returns its bytes.
[[nodiscard]] Bytes MakeArchive(
    const rad::FilePath& path, EntryList entries, const rad::ZipWriteOptions& options = {})
{
    rad::ZipWriter writer;
    EXPECT_TRUE(writer.Open(path, ZipWriteMode::Create, options));
    for (const auto& [name, content] : entries)
    {
        EXPECT_TRUE(writer.AddText(name, content)) << name;
    }
    EXPECT_TRUE(writer.Close());
    auto bytes = rad::File::ReadAllBytes(path);
    EXPECT_TRUE(bytes);
    return bytes ? std::move(bytes.value()) : Bytes();
}

[[nodiscard]] std::uint32_t GetField(const Bytes& archive, std::size_t offset, std::size_t width)
{
    std::uint32_t value = 0;
    for (std::size_t index = 0; index < width; ++index)
    {
        value |= std::to_integer<std::uint32_t>(archive[offset + index]) << (8 * index);
    }
    return value;
}

void SetField(Bytes& archive, std::size_t offset, std::size_t width, std::uint32_t value)
{
    for (std::size_t index = 0; index < width; ++index)
    {
        archive[offset + index] = static_cast<std::byte>(value >> (8 * index));
    }
}

// Requires an archive without a comment, so that the end record is its last 22 bytes.
[[nodiscard]] std::size_t CentralHeader(const Bytes& archive, std::size_t entryIndex)
{
    std::size_t offset = GetField(archive, archive.size() - 6, 4);
    for (std::size_t index = 0; index < entryIndex; ++index)
    {
        offset += CentralName + GetField(archive, offset + 28, 2) +
                  GetField(archive, offset + 30, 2) + GetField(archive, offset + 32, 2);
    }
    return offset;
}

[[nodiscard]] std::size_t EntryData(const Bytes& archive, std::size_t entryIndex)
{
    const std::size_t local = GetField(archive, CentralHeader(archive, entryIndex) + 42, 4);
    return local + 30 + GetField(archive, local + 26, 2) + GetField(archive, local + 28, 2);
}

// Replaces the stored name of an entry with one of the same length.
void RenameEntry(Bytes& archive, std::size_t entryIndex, std::string_view name)
{
    const auto header = CentralHeader(archive, entryIndex);
    ASSERT_EQ(GetField(archive, header + 28, 2), name.size());
    std::memcpy(archive.data() + header + CentralName, name.data(), name.size());
}

} // namespace

TEST(ZipWriter, RoundTrip)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);

    const auto compressible = CompressibleText(1024 * 1024 + 17);
    const auto random = RandomText(300 * 1000);
    const auto source = directory.path / "source.txt";
    ASSERT_NO_FATAL_FAILURE(WriteFile(source, compressible));
    const auto sourceTime = AgeFile(source);

    const std::vector<std::pair<std::string, std::string>> expected = {
        {"empty.txt", ""},
        {"text.txt", "hello"},
        {"nested/deep/random.bin", random},
        {"\xE6\x95\xB0\xE6\x8D\xAE/\xE7\x8C\xAB.txt", "unicode"},
        {"from-file.txt", compressible},
    };

    for (const auto& options : {
             rad::ZipWriteOptions{rad::ZipCompression::Store},
             rad::ZipWriteOptions{rad::ZipCompression::Deflate, 1},
             rad::ZipWriteOptions{rad::ZipCompression::Deflate, 9},
         })
    {
        SCOPED_TRACE(::testing::Message() << "level " << options.level);
        const bool deflate = options.compression == rad::ZipCompression::Deflate;
        const auto path = directory.path / "roundtrip.zip";
        {
            rad::ZipWriter writer;
            ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create, options));
            ASSERT_TRUE(writer.AddBytes("empty.txt", {}));
            ASSERT_TRUE(writer.AddText("text.txt", "hello"));
            ASSERT_TRUE(writer.AddBytes("nested/deep/random.bin", AsBytes(random)));
            ASSERT_TRUE(writer.AddText(expected[3].first, "unicode"));
            ASSERT_TRUE(writer.AddFile("from-file.txt", source));
            ASSERT_TRUE(writer.Close());
            EXPECT_FALSE(writer.IsOpen());
        }

        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        const auto entries = reader.Entries();
        ASSERT_EQ(entries.size(), expected.size());

        // The directory lists what was written, in order.
        for (std::size_t index = 0; index < entries.size(); ++index)
        {
            const auto& entry = entries[index];
            const auto& [name, content] = expected[index];
            SCOPED_TRACE(name);
            EXPECT_EQ(entry.name, name);
            EXPECT_EQ(entry.index, index);
            EXPECT_EQ(entry.uncompressedSize, content.size());
            EXPECT_EQ(entry.crc32, rad::Crc32::Compute(content.data(), content.size()));
            EXPECT_FALSE(entry.isDirectory);
            EXPECT_FALSE(entry.isSymlink);
            EXPECT_FALSE(entry.isEncrypted);
            // Empty entries are always stored.
            EXPECT_EQ(
                entry.compression, deflate && !content.empty() ? rad::ZipCompression::Deflate
                                                               : rad::ZipCompression::Store);
            EXPECT_EQ(reader.Find(name), &entry);
        }
        if (deflate)
        {
            EXPECT_LT(entries[4].compressedSize, entries[4].uncompressedSize / 2);
        }
        else
        {
            EXPECT_EQ(entries[4].compressedSize, entries[4].uncompressedSize);
        }
        // A file keeps its modification time to the second, independent of the time zone.
        EXPECT_EQ(entries[4].modifiedTime, sourceTime);

        // Every entry reads back intact, by entry and by name, as bytes and as text.
        for (const auto& [name, content] : expected)
        {
            SCOPED_TRACE(name);
            const auto text = reader.ReadText(name);
            ASSERT_TRUE(text) << rad::FormatZipError(text.error());
            EXPECT_TRUE(text.value() == content);
            const auto bytes = reader.ReadBytes(*reader.Find(name));
            ASSERT_TRUE(bytes) << rad::FormatZipError(bytes.error());
            EXPECT_TRUE(std::ranges::equal(bytes.value(), AsBytes(content)));
        }

        // The same archive reads from memory.
        const auto archive = rad::File::ReadAllBytes(path);
        ASSERT_TRUE(archive);
        rad::ZipReader memoryReader;
        ASSERT_TRUE(memoryReader.OpenMemory(archive.value()));
        EXPECT_EQ(EntryNames(memoryReader), EntryNames(reader));
        const auto text = memoryReader.ReadText("from-file.txt");
        ASSERT_TRUE(text) << rad::FormatZipError(text.error());
        EXPECT_TRUE(text.value() == compressible);
    }
}

TEST(ZipWriter, CommitsOnClose)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto listing = [&] { return ReadTree(directory.path); };

    // Nothing appears at the destination until Close, and no temporary file is left behind.
    {
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        EXPECT_TRUE(writer.IsOpen());
        ASSERT_TRUE(writer.AddText("a.txt", "first"));
        EXPECT_FALSE(std::filesystem::exists(path));
        ASSERT_TRUE(writer.Close());
        EXPECT_EQ(listing().size(), 1U);

        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(reader.ReadText("a.txt").value(), "first");
    }
    const auto committed = ReadFile(path);

    // Closing an unchanged archive must not even replace it with an identical file.
    {
        const auto time = AgeFile(path);
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.Close());
        EXPECT_EQ(
            std::chrono::floor<std::chrono::seconds>(std::filesystem::last_write_time(path)), time);
    }

    // Failed edits discard pending replacements and preserve the original archive.
    {
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        ASSERT_NO_FATAL_FAILURE(ExpectError(writer.AddText("a.txt", ""), ZipErrc::DuplicateEntry));
        EXPECT_FALSE(writer.Close());
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.WriteText("a.txt", "abandoned"));
        ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Remove("missing"), ZipErrc::EntryNotFound));
        EXPECT_FALSE(writer.Close());
        EXPECT_EQ(ReadFile(path), committed);
    }

    // An abandoned writer leaves the existing destination untouched.
    {
        {
            rad::ZipWriter writer;
            ASSERT_TRUE(writer.Open(path));
            ASSERT_TRUE(writer.AddText("b.txt", CompressibleText(100000)));
            EXPECT_EQ(ReadFile(path), committed);
        }
        EXPECT_EQ(listing().size(), 1U);
        EXPECT_EQ(ReadFile(path), committed);

        // Reopening discards the unfinished archive in the same way.
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddText("b.txt", "second"));
        ASSERT_TRUE(writer.Open(directory.path / "other.zip"));
        ASSERT_TRUE(writer.Close());
        EXPECT_EQ(ReadFile(path), committed);
        EXPECT_EQ(listing().size(), 2U);
    }
    ASSERT_TRUE(std::filesystem::remove(directory.path / "other.zip"));

    // The first failure invalidates the archive: every later call repeats it.
    {
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddText("b.txt", "second"));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            writer.AddFile("c.txt", directory.path / "missing.txt"),
            std::errc::no_such_file_or_directory));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(writer.AddText("d.txt", "third"), std::errc::no_such_file_or_directory));
        EXPECT_TRUE(writer.IsOpen());
        ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Close(), std::errc::no_such_file_or_directory));
        EXPECT_FALSE(writer.IsOpen());
        EXPECT_EQ(listing().size(), 1U);
        EXPECT_EQ(ReadFile(path), committed);
    }

    // Invalid destinations and options are rejected without disturbing an open archive.
    {
        rad::ZipWriter writer;
        ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Close(), std::errc::bad_file_descriptor));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(writer.AddText("a.txt", ""), std::errc::bad_file_descriptor));

        ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
        ASSERT_TRUE(writer.AddText("e.txt", "kept"));
        ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Open({}), std::errc::invalid_argument));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            writer.Open(path, static_cast<ZipWriteMode>(99)), std::errc::invalid_argument));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            writer.Open(path, ZipWriteMode::Update, {.level = 0}), std::errc::invalid_argument));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            writer.Open(path, ZipWriteMode::Update, {.level = 10}), std::errc::invalid_argument));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(writer.Open(directory.path), std::errc::is_a_directory));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            writer.Open(directory.path / "missing" / "archive.zip"),
            std::errc::no_such_file_or_directory));
        ASSERT_TRUE(writer.Close());

        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(EntryNames(reader), std::vector<std::string>{"e.txt"});
    }
}

TEST(ZipWriter, UpdatesExistingArchive)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto content = RandomText(350000);
    const auto original = MakeArchive(
        path, {{"keep", content}, {"replace", "old"}, {"dir/drop", "drop"}, {"empty", ""}});
    rad::ZipWriter writer;

    // Only new data uses Store; the retained Deflate stream must match byte for byte.
    {
        const auto source = directory.path / "source";
        ASSERT_NO_FATAL_FAILURE(WriteFile(source, "updated"));
        ASSERT_TRUE(writer.Open(path, ZipWriteMode::Update, {rad::ZipCompression::Store}));
        ASSERT_TRUE(writer.WriteBytes("new", AsBytes("added")));
        ASSERT_TRUE(writer.WriteFile("replace", source));
        ASSERT_TRUE(writer.Remove("dir/drop"));
        EXPECT_FALSE(writer.Contains("dir/drop"));
        ASSERT_TRUE(writer.AddText("dir", "now a file"));
        EXPECT_EQ(rad::File::ReadAllBytes(path).value(), original);
        ASSERT_TRUE(writer.Close());
        const auto updated = rad::File::ReadAllBytes(path).value();
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(updated));
        ASSERT_EQ(
            EntryNames(reader),
            (std::vector<std::string>{"keep", "replace", "empty", "new", "dir"}));
        // Sequential readers must see the same order as the central directory.
        for (std::size_t index = 1; index < reader.Entries().size(); ++index)
        {
            EXPECT_LT(
                GetField(updated, CentralHeader(updated, index - 1) + 42, 4),
                GetField(updated, CentralHeader(updated, index) + 42, 4));
        }
        EXPECT_EQ(reader.Entries()[1].compression, rad::ZipCompression::Store);
        EXPECT_EQ(reader.ReadText("replace").value(), "updated");
        EXPECT_EQ(reader.ReadText("new").value(), "added");
        EXPECT_EQ(reader.ReadText("empty").value(), "");
        EXPECT_EQ(reader.ReadText("keep").value(), content);
        const auto* kept = reader.Find("keep");
        ASSERT_NE(kept, nullptr);
        EXPECT_EQ(kept->compression, rad::ZipCompression::Deflate);
        const auto size = GetField(original, CentralHeader(original, 0) + CentralCompressedSize, 4);
        ASSERT_EQ(kept->compressedSize, size);
        EXPECT_EQ(
            std::memcmp(
                original.data() + EntryData(original, 0),
                updated.data() + EntryData(updated, kept->index), size),
            0);
    }
}

TEST(ZipWriter, ReplacesPendingEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    static_cast<void>(
        MakeArchive(path, {{"again", "old"}, {"keep", "original"}, {"replace", "old"}}));

    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.WriteText("replace", "first"));
    ASSERT_TRUE(writer.AddText("new", "first"));
    ASSERT_TRUE(writer.Remove("again"));
    ASSERT_TRUE(writer.AddText("again", "recreated"));
    ASSERT_TRUE(writer.WriteText("new", "second"));
    ASSERT_TRUE(writer.WriteText("replace", "last"));
    ASSERT_TRUE(writer.AddText("temporary", "discard"));
    EXPECT_TRUE(writer.Contains("temporary"));
    ASSERT_TRUE(writer.Remove("temporary"));
    EXPECT_FALSE(writer.Contains("temporary"));
    ASSERT_TRUE(writer.Close());

    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    EXPECT_EQ(EntryNames(reader), (std::vector<std::string>{"keep", "replace", "new", "again"}));
    EXPECT_EQ(reader.ReadText("replace").value(), "last");
    EXPECT_EQ(reader.ReadText("new").value(), "second");
    EXPECT_EQ(reader.ReadText("again").value(), "recreated");
    EXPECT_EQ(reader.ReadText("keep").value(), "original");
}

TEST(ZipWriter, KeepsOrderAcrossUpdates)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    rad::ZipWriter writer;

    // Replacing an entry while creating the archive retains its first insertion position.
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
    ASSERT_TRUE(writer.AddText("first", "old"));
    ASSERT_TRUE(writer.AddText("drop", ""));
    ASSERT_TRUE(writer.AddText("second", ""));
    ASSERT_TRUE(writer.WriteText("first", "updated"));
    ASSERT_TRUE(writer.Close());

    // Deletion alone and separate additions preserve the order of surviving entries.
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.Remove("drop"));
    ASSERT_TRUE(writer.Close());
    for (const auto* name : {"third", "fourth"})
    {
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddText(name, ""));
        ASSERT_TRUE(writer.Close());
    }
    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    EXPECT_EQ(EntryNames(reader), (std::vector<std::string>{"first", "second", "third", "fourth"}));
    EXPECT_EQ(reader.ReadText("first").value(), "updated");
}

TEST(ZipWriter, RejectsConflictingArchiveEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto archive = MakeArchive(path, {{"a", "first"}, {"b", "second"}, {"c/d", "nested"}});

    // The second entry either duplicates a file or shadows the parent of another entry.
    for (const auto* name : {"a", "c"})
    {
        SCOPED_TRACE(name);
        auto conflict = archive;
        ASSERT_NO_FATAL_FAILURE(RenameEntry(conflict, 1, name));
        ASSERT_TRUE(rad::File::WriteBytes(path, conflict));
        rad::ZipWriter writer;
        const auto opened = writer.Open(path);
        ASSERT_NO_FATAL_FAILURE(ExpectError(opened, ZipErrc::DuplicateEntry));
        EXPECT_EQ(opened.error().entryName, name == std::string_view("a") ? "a" : "c/d");
        EXPECT_EQ(opened.error().path, path);
        EXPECT_EQ(rad::File::ReadAllBytes(path).value(), conflict);
        ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
        ASSERT_TRUE(writer.Close());
        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_TRUE(reader.Entries().empty());
    }
}

TEST(ZipWriter, OverwritesOnlyWhenRequested)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    ASSERT_NO_FATAL_FAILURE(WriteFile(path, "not a zip"));
    rad::ZipWriter writer;
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Open(path), ZipErrc::InvalidArchive));
    ASSERT_NO_FATAL_FAILURE(
        ExpectError(writer.Open(path, ZipWriteMode::Append), ZipErrc::InvalidArchive));
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
    ASSERT_TRUE(writer.AddText("file", "new"));
    EXPECT_EQ(ReadFile(path), "not a zip");
    ASSERT_TRUE(writer.Close());
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
    ASSERT_TRUE(writer.Close());
    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    EXPECT_TRUE(reader.Entries().empty());
}

TEST(ZipWriter, AppendsInPlace)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto link = directory.path / "link.zip";
    rad::ZipWriter writer;

    // Append creates missing archives and accepts an empty central directory.
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_TRUE(writer.Close());
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_TRUE(writer.AddText("first", "original"));
    ASSERT_TRUE(writer.Close());
    const auto original = rad::File::ReadAllBytes(path).value();
    std::filesystem::create_hard_link(path, link);

    // The same file and local records survive; the old directory becomes the new header.
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append, {rad::ZipCompression::Store}));
    EXPECT_TRUE(writer.Contains("first"));
    ASSERT_TRUE(writer.AddText("second", "added"));
    ASSERT_TRUE(writer.AddDirectory("empty"));
    ASSERT_TRUE(writer.Close());
    EXPECT_TRUE(std::filesystem::equivalent(path, link));
    const auto updated = rad::File::ReadAllBytes(link).value();
    const auto start = CentralHeader(original, 0);
    ASSERT_GT(updated.size(), original.size());
    EXPECT_EQ(std::memcmp(original.data(), updated.data(), start), 0);
    EXPECT_EQ(GetField(updated, CentralHeader(updated, 1) + 42, 4), start);
    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(updated));
    ASSERT_EQ(EntryNames(reader), (std::vector<std::string>{"first", "second", "empty/"}));
    EXPECT_EQ(reader.Entries()[1].compression, rad::ZipCompression::Store);
    EXPECT_EQ(reader.ReadText("first").value(), "original");
    EXPECT_EQ(reader.ReadText("second").value(), "added");
    EXPECT_TRUE(reader.Verify());
}

TEST(ZipWriter, RestrictsAppendToNewEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto original = MakeArchive(path, {{"existing", "data"}});
    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_TRUE(writer.Close());
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.AddText("existing", ""), ZipErrc::DuplicateEntry));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Close(), ZipErrc::DuplicateEntry));

    // Even a write to a missing name is an unsupported edit, not an Add.
    const auto unsupported = std::errc::operation_not_supported;
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.WriteText("new", ""), unsupported));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.AddText("another", ""), unsupported));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Close(), unsupported));
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Remove("existing"), unsupported));
    EXPECT_FALSE(writer.Close());
    EXPECT_EQ(rad::File::ReadAllBytes(path).value(), original);

    // A missing archive is still subject to the same append-only contract.
    const auto missing = directory.path / "missing.zip";
    ASSERT_TRUE(writer.Open(missing, ZipWriteMode::Append));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.WriteDirectory("", directory.path), unsupported));
    EXPECT_FALSE(writer.Close());
    EXPECT_FALSE(std::filesystem::exists(missing));
}

TEST(ZipWriter, PreservesOriginalOnCopyFailure)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    auto original = MakeArchive(path, {{"keep", "old"}});
    // The central directory is readable, but the local header cannot be copied.
    original[0] = std::byte{};
    ASSERT_TRUE(rad::File::WriteBytes(path, original));
    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.AddText("new", "content"));
    const auto closed = writer.Close();
    ASSERT_NO_FATAL_FAILURE(ExpectError(closed, ZipErrc::InvalidArchive));
    EXPECT_EQ(closed.error().entryName, "keep");
    EXPECT_EQ(closed.error().path, std::filesystem::absolute(path));
    EXPECT_EQ(rad::File::ReadAllBytes(path).value(), original);
    EXPECT_EQ(ReadTree(directory.path).size(), 1U);
}

TEST(ZipWriter, RetainsFirstDirectoryError)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto source = directory.path / "source";
    const auto child = source / "sub" / "file.txt";
    ASSERT_NO_FATAL_FAILURE(WriteFile(child, "new"));
    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(directory.path / "archive.zip"));
    ASSERT_TRUE(writer.AddText("prefix/sub/file.txt", "old"));

    // A nested failure identifies the actual file, not just the source tree.
    {
        const auto added = writer.AddDirectory("prefix", source);
        ASSERT_NO_FATAL_FAILURE(ExpectError(added, ZipErrc::DuplicateEntry));
        EXPECT_EQ(added.error().entryName, "prefix/sub/file.txt");
        EXPECT_EQ(added.error().path, child);
    }

    // Later operations retain the original context, even after closing the writer.
    {
        const auto next = writer.Remove("unrelated");
        const auto closed = writer.Close();
        for (const auto* result : {&next, &closed})
        {
            ASSERT_NO_FATAL_FAILURE(ExpectError(*result, ZipErrc::DuplicateEntry));
            EXPECT_EQ(result->error().entryName, "prefix/sub/file.txt");
            EXPECT_EQ(result->error().path, child);
        }
    }
}

TEST(ZipWriter, EditsDirectoryEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    rad::ZipWriter writer;

    // An implied parent becomes an explicit directory only when requested.
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.AddText("dir/file", "data"));
    EXPECT_FALSE(writer.Contains("dir"));
    EXPECT_FALSE(writer.Contains("dir/file/"));
    ASSERT_TRUE(writer.AddDirectory("dir/"));
    ASSERT_TRUE(writer.AddDirectory("dir"));
    ASSERT_TRUE(writer.AddDirectory("empty"));
    EXPECT_TRUE(writer.Contains("dir"));
    ASSERT_TRUE(writer.Close());
    EXPECT_FALSE(writer.Contains("dir"));

    // The explicit entry survives removal of its last child.
    ASSERT_TRUE(writer.Open(path));
    ASSERT_NO_FATAL_FAILURE(ExpectError(writer.Remove("dir/"), std::errc::directory_not_empty));
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.Remove("dir/file"));
    ASSERT_TRUE(writer.Close());
    ASSERT_TRUE(writer.Open(path));
    EXPECT_TRUE(writer.Contains("dir/"));
    ASSERT_TRUE(writer.Remove("dir/"));
    ASSERT_TRUE(writer.Remove("empty"));
    ASSERT_TRUE(writer.Close());
    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    EXPECT_TRUE(reader.Entries().empty());
}

TEST(ZipWriter, ValidatesEntryNames)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    // A failure invalidates the writer, so each sequence gets its own.
    const auto add = [&](std::initializer_list<std::string_view> names)
    {
        rad::ZipWriter writer;
        EXPECT_TRUE(writer.Open(path));
        rad::ZipResult<void> result = rad::Success();
        for (const auto name : names)
        {
            result = writer.AddText(name, "x");
        }
        return result;
    };

    // Only plain relative paths can be written. Unlike the reader, the writer also rejects
    // '\' and a trailing '/'. ZipEntryName covers the rules themselves.
    for (const std::string_view name : {"../a", "a\\b", "a/"})
    {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(ExpectError(add({name}), ZipErrc::UnsafeEntryName));
    }
    ASSERT_NO_FATAL_FAILURE(ExpectError(add({"a\xFF"}), std::errc::illegal_byte_sequence));
    ASSERT_NO_FATAL_FAILURE(
        ExpectError(add({std::string(65534, 'a') + "\xC3\xA9"}), std::errc::filename_too_long));

    // Names that only Windows cannot extract are still valid archive content.
    EXPECT_TRUE(add({"aux.c", "a:b", "what?.txt", "trailing."}));

    // A name is used once and cannot be both a file and a directory.
    {
        EXPECT_TRUE(add({"a/b", "a/c", "b"}));
        ASSERT_NO_FATAL_FAILURE(ExpectError(add({"a", "a"}), ZipErrc::DuplicateEntry));
        ASSERT_NO_FATAL_FAILURE(ExpectError(add({"a", "a/b"}), ZipErrc::DuplicateEntry));
        ASSERT_NO_FATAL_FAILURE(ExpectError(add({"a/b/c", "a/b"}), ZipErrc::DuplicateEntry));
        ASSERT_NO_FATAL_FAILURE(ExpectError(add({"a/b/c", "a"}), ZipErrc::DuplicateEntry));
    }
}

TEST(ZipWriter, LimitsStoredNameBytes)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto file = std::string(65533, 'a') + "\xC3\xA9";
    const std::string folder(65534, 'b');
    rad::ZipWriter writer;

    // Both stored names fill the 16-bit length field, including the directory marker.
    {
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddText(file, "data"));
        ASSERT_TRUE(writer.AddDirectory(folder));
        ASSERT_TRUE(writer.Close());
        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        ASSERT_NE(reader.Find(file), nullptr);
        EXPECT_EQ(reader.ReadText(file).value(), "data");
        ASSERT_NE(reader.Find(folder + '/'), nullptr);
        EXPECT_TRUE(reader.Find(folder + '/')->isDirectory);
    }

    // The same byte budget applies when loading and editing an existing directory.
    {
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.Remove(file));
        ASSERT_TRUE(writer.Remove(folder + '/'));
        ASSERT_TRUE(writer.Close());
    }

    // An implicit or explicit trailing slash would exceed the limit by one byte.
    for (const auto& suffix : {"x", "x/"})
    {
        ASSERT_TRUE(writer.Open(path));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(writer.AddDirectory(folder + suffix), std::errc::filename_too_long));
    }
}

TEST(ZipWriter, AddDirectory)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto source = directory.path / "source";
    for (const auto* file : {"b.txt", "a/2.txt", "a/1.txt", "a/x/deep.txt", "Z.txt"})
    {
        ASSERT_NO_FATAL_FAILURE(WriteFile(source / file, file));
    }
    ASSERT_TRUE(std::filesystem::create_directories(source / "empty"));
    const auto path = directory.path / "archive.zip";

    // Entries follow the byte order of their names, with directories before their contents.
    {
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddDirectory("", source));
        ASSERT_TRUE(writer.Close());

        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(
            EntryNames(reader),
            (std::vector<std::string>{
                "Z.txt", "a/", "a/1.txt", "a/2.txt", "a/x/", "a/x/deep.txt", "b.txt", "empty/"}));
        EXPECT_TRUE(reader.Find("empty/")->isDirectory);
        EXPECT_EQ(reader.Find("empty/")->uncompressedSize, 0U);
        EXPECT_EQ(reader.ReadText("a/x/deep.txt").value(), "a/x/deep.txt");
    }

    // Trees can be placed below a prefix and merged, but entries cannot collide.
    {
        const auto extra = directory.path / "extra";
        ASSERT_NO_FATAL_FAILURE(WriteFile(extra / "a" / "3.txt", "three"));

        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create));
        ASSERT_TRUE(writer.AddText("pkg/data/first.txt", "first"));
        ASSERT_TRUE(writer.AddDirectory("pkg/data/", source / "a"));
        ASSERT_TRUE(writer.AddDirectory("pkg/data", extra / "a"));
        ASSERT_TRUE(writer.Close());

        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(
            EntryNames(reader),
            (std::vector<std::string>{
                "pkg/data/first.txt", "pkg/data/", "pkg/data/1.txt", "pkg/data/2.txt",
                "pkg/data/x/", "pkg/data/x/deep.txt", "pkg/data/3.txt"}));

        ASSERT_TRUE(writer.Open(path));
        ASSERT_TRUE(writer.AddDirectory("", source));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(writer.AddDirectory("", source), ZipErrc::DuplicateEntry));
    }

    // The source must be a directory.
    {
        rad::ZipWriter writer;
        ASSERT_TRUE(writer.Open(path));
        EXPECT_FALSE(writer.AddDirectory("", source / "b.txt"));
        ASSERT_TRUE(writer.Open(path));
        EXPECT_FALSE(writer.AddDirectory("", source / "missing"));
    }
}

TEST(ZipWriter, MergesDirectory)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    const auto source = directory.path / "source";
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "sub" / "replace", "updated"));
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "new", "added"));
    static_cast<void>(MakeArchive(path, {{"pkg/sub/replace", "old"}, {"pkg/keep", "original"}}));

    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(path));
    ASSERT_TRUE(writer.WriteDirectory("pkg/", source));
    ASSERT_TRUE(writer.Close());

    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    EXPECT_EQ(
        EntryNames(reader),
        (std::vector<std::string>{"pkg/sub/replace", "pkg/keep", "pkg/", "pkg/new", "pkg/sub/"}));
    EXPECT_EQ(reader.ReadText("pkg/keep").value(), "original");
    EXPECT_EQ(reader.ReadText("pkg/sub/replace").value(), "updated");
    EXPECT_EQ(reader.ReadText("pkg/new").value(), "added");
}

TEST(ZipWriter, WritesZip64ForManyEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "many.zip";
    // More entries than the 16-bit count of the classic end record can hold.
    constexpr std::size_t count = 66000;
    const auto name = [](std::size_t index) { return "entries/" + std::to_string(index); };

    rad::ZipWriter writer;
    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Create, {rad::ZipCompression::Store}));
    for (std::size_t index = 0; index < count; ++index)
    {
        ASSERT_TRUE(writer.AddText(name(index), index % 2 == 0 ? "even" : ""));
    }
    ASSERT_TRUE(writer.Close());

    ASSERT_TRUE(writer.Open(path, ZipWriteMode::Append));
    ASSERT_TRUE(writer.AddText("last", "appended"));
    ASSERT_TRUE(writer.Close());
    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    ASSERT_EQ(reader.Entries().size(), count + 1);
    EXPECT_EQ(reader.ReadText("last").value(), "appended");
    for (const std::size_t index : {std::size_t{0}, std::size_t{65535}, count - 1})
    {
        ASSERT_NE(reader.Find(name(index)), nullptr);
        EXPECT_EQ(reader.Find(name(index))->index, index);
        EXPECT_EQ(reader.ReadText(name(index)).value(), index % 2 == 0 ? "even" : "");
    }
}

TEST(ZipReader, ReadChunks)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto content = RandomText(700000);
    for (const auto method : {rad::ZipCompression::Store, rad::ZipCompression::Deflate})
    {
        SCOPED_TRACE(static_cast<int>(method));
        auto archive = MakeArchive(
            directory.path / "chunks.zip", {{"data", content}, {"empty", ""}}, {method});
        rad::ZipReader reader;
        std::size_t calls = 0;
        std::size_t offset = 0;
        const auto consume = [&](rad::Span<const std::byte> chunk)
        {
            EXPECT_FALSE(chunk.empty());
            EXPECT_TRUE(std::ranges::equal(chunk, AsBytes(content).subspan(offset, chunk.size())));
            offset += chunk.size();
            ++calls;
            return rad::Success();
        };

        // Rejected reads and empty entries do not deliver any bytes.
        {
            ASSERT_TRUE(reader.OpenMemory(archive, {.maxEntrySize = content.size() - 1}));
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ReadChunks("data", consume), ZipErrc::LimitExceeded));
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ReadChunks("missing", consume), ZipErrc::EntryNotFound));
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ReadChunks("empty", {}), std::errc::invalid_argument));
            ASSERT_TRUE(reader.ReadChunks("empty", consume));
            EXPECT_EQ(calls, 0U);
        }

        // Both overloads stream in order. A late CRC error does not retract delivered data.
        {
            ASSERT_TRUE(reader.OpenMemory(archive, {.maxEntrySize = content.size()}));
            ASSERT_TRUE(reader.ReadChunks(reader.Entries()[0], consume));
            EXPECT_GT(calls, 1U);
            EXPECT_EQ(offset, content.size());
            reader.Close();
            offset = 0;
            const auto crc = CentralHeader(archive, 0) + CentralCrc;
            SetField(archive, crc, 4, GetField(archive, crc, 4) ^ 1U);
            ASSERT_TRUE(reader.OpenMemory(archive));
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ReadChunks("data", consume), ZipErrc::ChecksumMismatch));
            EXPECT_EQ(offset, content.size());
        }
    }
}

TEST(ZipReader, StopsStreamingOnCallbackFailure)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto content = CompressibleText(700000);
    const auto archive = MakeArchive(directory.path / "stop.zip", {{"data", content}});
    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(archive));

    // Cancellation stops on the first chunk and preserves the consumer's error.
    {
        int calls = 0;
        const auto cancel = [&](rad::Span<const std::byte>)
        {
            ++calls;
            return rad::Failure(std::errc::operation_canceled);
        };
        const auto result = reader.ReadChunks("data", cancel);
        ASSERT_NO_FATAL_FAILURE(ExpectError(result, std::errc::operation_canceled));
        EXPECT_EQ(result.error().entryName, "data");
        EXPECT_EQ(calls, 1);
        ASSERT_TRUE(reader.Verify());
    }

    // Consumer exceptions propagate, but the entry is still closed for the next read.
    {
        const auto fail = [](rad::Span<const std::byte>) -> rad::Result<void>
        { throw std::system_error(std::make_error_code(std::errc::io_error)); };
        EXPECT_THROW(static_cast<void>(reader.ReadChunks("data", fail)), std::system_error);
        EXPECT_EQ(reader.ReadText("data").value(), content);
    }
}

TEST(ZipReader, Verify)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto content = CompressibleText(600000);
    auto archive = MakeArchive(directory.path / "archive.zip", {{"empty", ""}, {"data", content}});
    rad::ZipReader reader;
    ASSERT_NO_FATAL_FAILURE(ExpectError(reader.Verify(), std::errc::bad_file_descriptor));
    ASSERT_TRUE(reader.OpenMemory(archive));
    ASSERT_TRUE(reader.Verify());
    reader.Close();

    // A later CRC mismatch fails archive verification but not a check of the first entry.
    const auto crc = CentralHeader(archive, 1) + CentralCrc;
    SetField(archive, crc, 4, GetField(archive, crc, 4) ^ 1U);
    ASSERT_TRUE(reader.OpenMemory(archive));
    ASSERT_TRUE(reader.Verify(reader.Entries()[0]));
    const auto verified = reader.Verify();
    ASSERT_NO_FATAL_FAILURE(ExpectError(verified, ZipErrc::ChecksumMismatch));
    EXPECT_EQ(verified.error().entryName, "data");
    EXPECT_TRUE(verified.error().path.empty());
    ASSERT_NO_FATAL_FAILURE(
        ExpectError(reader.Verify(reader.Entries()[1]), ZipErrc::ChecksumMismatch));
}

TEST(ZipReader, ReportsArchiveAndEntry)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "archive.zip";
    ASSERT_FALSE(MakeArchive(path, {{"entry", "data"}}).empty());
    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    const auto result = reader.ReadText(std::string("missing.txt"));
    const auto destination = directory.path / "out.txt";
    const auto missing = reader.ExtractFile("missing.txt", destination);
    ASSERT_NO_FATAL_FAILURE(ExpectError(missing, ZipErrc::EntryNotFound));
    EXPECT_EQ(missing.error().path, destination);
    reader.Close();
    const auto closed = reader.ExtractFile("missing.txt", destination);
    ASSERT_NO_FATAL_FAILURE(ExpectError(closed, std::errc::bad_file_descriptor));
    EXPECT_EQ(closed.error().path, destination);
    ASSERT_NO_FATAL_FAILURE(ExpectError(result, ZipErrc::EntryNotFound));
    EXPECT_EQ(result.error().entryName, "missing.txt");
    EXPECT_EQ(result.error().path, path);
    const auto message = rad::FormatZipError(result.error());
    EXPECT_NE(message.find(result.error().code.message()), std::string::npos);
    EXPECT_NE(message.find("missing.txt"), std::string::npos);
    EXPECT_NE(message.find("archive.zip"), std::string::npos);
}

TEST(ZipReader, LooksUpEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto archive = MakeArchive(directory.path / "a.zip", {{"a.txt", "A"}, {"b.txt", "B"}});
    const auto other = MakeArchive(directory.path / "b.zip", {{"c.txt", "C"}, {"b.txt", "other"}});

    rad::ZipReader reader;
    // A closed reader has no entries and fails every read.
    {
        EXPECT_FALSE(reader.IsOpen());
        EXPECT_TRUE(reader.Entries().empty());
        EXPECT_EQ(reader.Find("a.txt"), nullptr);
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ReadBytes("a.txt"), std::errc::bad_file_descriptor));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(directory.path / "out"), std::errc::bad_file_descriptor));
    }

    ASSERT_TRUE(reader.OpenMemory(archive));
    // Name lookup is exact.
    {
        EXPECT_EQ(reader.Find("A.TXT"), nullptr);
        EXPECT_EQ(reader.Find("a.txt/"), nullptr);
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadText("A.TXT"), ZipErrc::EntryNotFound));
    }

    // Only the index and name identify a record, even across readers.
    {
        rad::ZipReader otherReader;
        ASSERT_TRUE(otherReader.OpenMemory(other));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ReadText(otherReader.Entries()[0]), std::errc::invalid_argument));
        const auto snapshot = otherReader.Entries()[1];
        otherReader.Close();
        EXPECT_EQ(reader.ReadText(snapshot).value(), "B");
        rad::ZipEntry outOfRange = reader.Entries()[1];
        outOfRange.index = 2;
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ReadBytes(outOfRange), std::errc::invalid_argument));
    }

    // A failed Open keeps the current archive; Close releases it.
    {
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.Open(directory.path / "missing.zip"), std::errc::no_such_file_or_directory));
        EXPECT_EQ(reader.ReadText("b.txt").value(), "B");
        reader.Close();
        EXPECT_FALSE(reader.IsOpen());
        EXPECT_TRUE(reader.Entries().empty());
    }
}

TEST(ZipReader, LimitsCentralDirectory)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto path = directory.path / "a.zip";
    auto archive = MakeArchive(path, {{"one", "A"}, {"two", "B"}});
    rad::ZipReader reader;

    // Both limits are inclusive. A failed reopen retains the original archive.
    {
        ASSERT_TRUE(reader.Open(path, {.maxEntries = 2, .maxTotalNameBytes = 6}));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.OpenMemory(archive, {.maxEntries = 1}), ZipErrc::LimitExceeded));
        const auto limited = reader.Open(path, {.maxTotalNameBytes = 5});
        ASSERT_NO_FATAL_FAILURE(ExpectError(limited, ZipErrc::LimitExceeded));
        EXPECT_EQ(limited.error().entryName, "two");
        EXPECT_EQ(limited.error().path, path);
        EXPECT_EQ(reader.ReadText("two").value(), "B");
    }

    // Count the decoded UTF-8 name, not the shorter stored CP437 bytes.
    {
        ASSERT_NO_FATAL_FAILURE(RenameEntry(archive, 1, "tw\x82"));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.OpenMemory(archive, {.maxTotalNameBytes = 6}), ZipErrc::LimitExceeded));
        ASSERT_TRUE(reader.OpenMemory(archive, {.maxTotalNameBytes = 7}));
    }

    // A failed reopen preserves the previous limits. A successful reopen resets them.
    {
        ASSERT_TRUE(reader.Open(path, {.maxEntrySize = 0}));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.OpenMemory(archive, {.maxEntries = 0}), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadText("two"), ZipErrc::LimitExceeded));
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(reader.ReadText("two").value(), "B");
    }
}

TEST(ZipReader, LimitsMemoryReads)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto archive =
        MakeArchive(directory.path / "a.zip", {{"data.txt", "abc"}, {"empty.txt", ""}});
    rad::ZipReader reader;
    // The limit is inclusive and enforced by each lookup form and result type.
    {
        ASSERT_TRUE(reader.OpenMemory(archive, {.maxEntrySize = 3}));
        EXPECT_EQ(reader.ReadText("data.txt").value(), "abc");
        EXPECT_TRUE(std::ranges::equal(reader.ReadBytes("data.txt").value(), AsBytes("abc")));
        ASSERT_TRUE(reader.OpenMemory(archive, {.maxEntrySize = 2}));
        ASSERT_NE(reader.Find("data.txt"), nullptr);
        const auto& entry = *reader.Find("data.txt");
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadText(entry), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadText("data.txt"), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadBytes(entry), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadBytes("data.txt"), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.Verify(entry), ZipErrc::LimitExceeded));
    }

    // A zero limit permits empty content, and copied metadata cannot bypass the limit.
    {
        ASSERT_TRUE(reader.OpenMemory(archive, {.maxEntrySize = 0}));
        EXPECT_TRUE(reader.ReadText("empty.txt").value().empty());
        EXPECT_TRUE(reader.ReadBytes("empty.txt").value().empty());
        auto copy = *reader.Find("data.txt");
        copy.uncompressedSize = 0;
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadBytes(copy), ZipErrc::LimitExceeded));
    }
}

TEST(ZipReader, RejectsDamagedArchives)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto text = CompressibleText(5000);
    const auto stored = MakeArchive(
        directory.path / "stored.zip", {{"a.txt", text}, {"b.txt", "intact"}},
        {rad::ZipCompression::Store});
    const auto deflated =
        MakeArchive(directory.path / "deflated.zip", {{"a.txt", text}, {"b.txt", "intact"}});
    const auto readFirst = [](const Bytes& archive) -> rad::ZipResult<std::string>
    {
        rad::ZipReader reader;
        if (auto opened = reader.OpenMemory(archive); !opened)
        {
            return rad::Failure(opened.error());
        }
        auto first = reader.ReadText("a.txt");
        // A failed read does not disturb the reader.
        EXPECT_EQ(reader.ReadText("b.txt").value(), "intact");
        return first;
    };
    ASSERT_EQ(readFirst(stored).value(), text);
    ASSERT_EQ(readFirst(deflated).value(), text);

    // Input that is not an archive, or lost its end.
    {
        rad::ZipReader reader;
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.OpenMemory({}), ZipErrc::InvalidArchive));
        const auto noise = RandomText(4096);
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.OpenMemory(AsBytes(noise)), ZipErrc::InvalidArchive));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.OpenMemory(std::span(stored).first(stored.size() - 1)),
            ZipErrc::InvalidArchive));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.OpenMemory(std::span(stored).first(stored.size() / 2)),
            ZipErrc::InvalidArchive));

        const auto path = directory.path / "noise.zip";
        ASSERT_TRUE(rad::File::WriteText(path, noise));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.Open(path), ZipErrc::InvalidArchive));
        EXPECT_FALSE(reader.IsOpen());
    }

    // Data that no longer matches its checksum.
    {
        auto archive = stored;
        archive[EntryData(archive, 0) + 100] ^= std::byte{0x01};
        ASSERT_NO_FATAL_FAILURE(ExpectError(readFirst(archive), ZipErrc::ChecksumMismatch));

        for (const auto* original : {&stored, &deflated})
        {
            archive = *original;
            const auto crc = CentralHeader(archive, 0) + CentralCrc;
            SetField(archive, crc, 4, GetField(archive, crc, 4) ^ 1);
            ASSERT_NO_FATAL_FAILURE(ExpectError(readFirst(archive), ZipErrc::ChecksumMismatch));
        }

        // Damaged deflate data fails as a broken stream or as a checksum mismatch.
        archive = deflated;
        archive[EntryData(archive, 0) + 40] ^= std::byte{0x10};
        EXPECT_FALSE(readFirst(archive));
    }

    // An impossible later size must fail before the first file is replaced.
    {
        auto archive = stored;
        SetField(archive, CentralHeader(archive, 1) + CentralUncompressedSize, 4, 7);
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(archive));
        const auto output = directory.path / "out";
        ASSERT_NO_FATAL_FAILURE(WriteFile(output / "a.txt", "original"));
        const auto result = reader.ExtractAll(output, {.overwrite = true});
        ASSERT_NO_FATAL_FAILURE(ExpectError(result, ZipErrc::InvalidArchive));
        EXPECT_EQ(result.error().entryName, "b.txt");
        EXPECT_EQ(ReadFile(output / "a.txt"), "original");
        EXPECT_FALSE(std::filesystem::exists(output / "b.txt"));
    }

    // Declared sizes that disagree with the data, in either direction.
    for (const auto* original : {&stored, &deflated})
    {
        for (const auto field : {CentralCompressedSize, CentralUncompressedSize})
        {
            for (const int change : {-1, 1})
            {
                SCOPED_TRACE(::testing::Message() << field << (change < 0 ? " -" : " +"));
                auto archive = *original;
                const auto offset = CentralHeader(archive, 0) + field;
                SetField(
                    archive, offset, 4,
                    GetField(archive, offset, 4) + static_cast<std::uint32_t>(change));
                ASSERT_NO_FATAL_FAILURE(ExpectError(readFirst(archive), ZipErrc::InvalidArchive));
            }
        }
    }

    // A size that the compressed data could never produce is rejected up front.
    {
        auto archive = deflated;
        SetField(archive, CentralHeader(archive, 0) + CentralUncompressedSize, 4, 0xFFFFFFF0);
        ASSERT_NO_FATAL_FAILURE(ExpectError(readFirst(archive), ZipErrc::InvalidArchive));

        archive = deflated;
        SetField(archive, CentralHeader(archive, 0) + CentralCompressedSize, 4, 0x7FFFFFFF);
        ASSERT_NO_FATAL_FAILURE(ExpectError(readFirst(archive), ZipErrc::InvalidArchive));
    }
}

TEST(ZipReader, ReportsUnsupportedEntries)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto original =
        MakeArchive(directory.path / "a.zip", {{"a.txt", "target"}, {"b.txt", "intact"}});
    const auto destination = directory.path / "out";
    const auto expectNotExtracted = [&](rad::ZipReader& reader)
    {
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.ExtractFile(reader.Entries()[0], destination), ZipErrc::Unsupported));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ExtractAll(destination), ZipErrc::Unsupported));
        EXPECT_FALSE(std::filesystem::exists(destination));
        EXPECT_EQ(reader.ReadText("b.txt").value(), "intact");
    };

    // Encrypted entries are listed but not read.
    {
        auto archive = original;
        SetField(archive, CentralHeader(archive, 0) + CentralFlags, 2, 0x0801);
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(archive));
        EXPECT_TRUE(reader.Entries()[0].isEncrypted);
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadText("a.txt"), ZipErrc::Unsupported));
        ASSERT_NO_FATAL_FAILURE(expectNotExtracted(reader));
    }

    // So are compression methods other than store and deflate.
    {
        auto archive = original;
        SetField(archive, CentralHeader(archive, 0) + CentralMethod, 2, 93);
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(archive));
        EXPECT_FALSE(reader.Entries()[0].compression);
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ReadBytes("a.txt"), ZipErrc::Unsupported));
        ASSERT_NO_FATAL_FAILURE(expectNotExtracted(reader));
    }

    // A symbolic link can be read as its target path, but is never created.
    {
        auto archive = original;
        const auto header = CentralHeader(archive, 0);
        SetField(archive, header + CentralVersionMadeBy + 1, 1, 3);
        SetField(archive, header + CentralExternalAttributes, 4, 0120777U << 16);
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(archive));
        EXPECT_TRUE(reader.Entries()[0].isSymlink);
        EXPECT_FALSE(reader.Entries()[0].isDirectory);
        EXPECT_EQ(reader.ReadText("a.txt").value(), "target");
        ASSERT_NO_FATAL_FAILURE(expectNotExtracted(reader));
    }
}

TEST(ZipReader, DecodesEntryNames)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    auto archive = MakeArchive(directory.path / "a.zip", {{"ab/cd.txt", "legacy"}, {"dir", ""}});
    // A CP437 name with a Windows separator, and a directory marked only by its attributes.
    ASSERT_NO_FATAL_FAILURE(RenameEntry(archive, 0, "\x82_\\cd.txt"));
    const auto directoryHeader = CentralHeader(archive, 1);
    SetField(archive, directoryHeader + CentralVersionMadeBy + 1, 1, 0);
    SetField(archive, directoryHeader + CentralExternalAttributes, 4, 0x10);

    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(archive));
    EXPECT_EQ(EntryNames(reader), (std::vector<std::string>{"\xC3\xA9_/cd.txt", "dir/"}));
    EXPECT_TRUE(reader.Entries()[1].isDirectory);
    EXPECT_EQ(reader.ReadText("\xC3\xA9_/cd.txt").value(), "legacy");

    ASSERT_TRUE(reader.ExtractAll(directory.path / "out"));
    EXPECT_EQ(
        ReadTree(directory.path / "out"),
        (std::map<std::string, std::string>{
            {"\xC3\xA9_/", ""}, {"\xC3\xA9_/cd.txt", "legacy"}, {"dir/", ""}}));
}

TEST(ZipReader, ExtractAll)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto source = directory.path / "source";
    const auto large = CompressibleText(700 * 1000);
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "top.txt", "top"));
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "a" / "b" / "large.txt", large));
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "a" / "empty.txt", ""));
    ASSERT_TRUE(std::filesystem::create_directories(source / "hollow" / "inner"));
    const auto topTime = AgeFile(source / "top.txt");
    const auto path = directory.path / "archive.zip";
    ASSERT_TRUE(rad::CreateZip(path, source));

    rad::ZipReader reader;
    ASSERT_TRUE(reader.Open(path));
    const auto expected = ReadTree(source);
    ASSERT_EQ(expected.size(), 7U);

    // The tree is recreated, with empty directories and modification times.
    {
        const auto destination = directory.path / "out" / "nested";
        ASSERT_TRUE(reader.ExtractAll(destination));
        EXPECT_EQ(ReadTree(destination), expected);
        EXPECT_EQ(std::filesystem::last_write_time(destination / "top.txt"), topTime);

        rad::ZipExtractOptions options;
        options.restoreModifiedTime = false;
        const auto untimed = directory.path / "untimed";
        ASSERT_TRUE(reader.ExtractAll(untimed, options));
        EXPECT_GT(std::filesystem::last_write_time(untimed / "top.txt"), topTime);
    }

    // Existing files are kept unless overwriting is requested.
    {
        const auto destination = directory.path / "existing";
        ASSERT_NO_FATAL_FAILURE(WriteFile(destination / "top.txt", "old"));
        ASSERT_NO_FATAL_FAILURE(WriteFile(destination / "unrelated.txt", "kept"));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination), std::errc::file_exists));
        EXPECT_EQ(ReadFile(destination / "top.txt"), "old");

        rad::ZipExtractOptions options;
        options.overwrite = true;
        ASSERT_TRUE(reader.ExtractAll(destination, options));
        ASSERT_TRUE(reader.ExtractAll(destination, options));
        auto withUnrelated = expected;
        withUnrelated.emplace("unrelated.txt", "kept");
        EXPECT_EQ(ReadTree(destination), withUnrelated);

        // A directory is not replaced by a file.
        ASSERT_TRUE(std::filesystem::remove(destination / "top.txt"));
        ASSERT_TRUE(std::filesystem::create_directory(destination / "top.txt"));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination, options), std::errc::is_a_directory));
    }

    // Limits are checked against the whole archive before anything is written.
    {
        const auto destination = directory.path / "limited";
        const std::uint64_t totalSize = large.size() + 3;
        ASSERT_TRUE(reader.Open(path, {.maxTotalSize = totalSize - 1}));
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.Verify(), ZipErrc::LimitExceeded));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination), ZipErrc::LimitExceeded));
        EXPECT_FALSE(std::filesystem::exists(destination));

        ASSERT_TRUE(reader.Open(path, {.maxTotalSize = totalSize}));
        ASSERT_TRUE(reader.Verify());
        ASSERT_TRUE(reader.ExtractAll(destination));
        EXPECT_EQ(ReadTree(destination), expected);
    }

    // A later oversized entry is rejected before creating or replacing any earlier files.
    {
        const auto archive = MakeArchive(
            directory.path / "entry-limits.zip", {{"first.txt", "a"}, {"large.txt", "abc"}});
        rad::ZipReader limitedReader;
        ASSERT_TRUE(limitedReader.OpenMemory(archive, {.maxEntrySize = 2}));
        rad::ZipExtractOptions options;
        options.overwrite = true;
        const auto missing = directory.path / "limited-missing";
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(limitedReader.ExtractAll(missing, options), ZipErrc::LimitExceeded));
        EXPECT_FALSE(std::filesystem::exists(missing));

        const auto existing = directory.path / "limited-existing";
        ASSERT_NO_FATAL_FAILURE(WriteFile(existing / "first.txt", "kept"));
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(limitedReader.ExtractAll(existing, options), ZipErrc::LimitExceeded));
        EXPECT_EQ(ReadTree(existing), (std::map<std::string, std::string>{{"first.txt", "kept"}}));

        ASSERT_TRUE(limitedReader.OpenMemory(archive, {.maxEntrySize = 3}));
        ASSERT_TRUE(limitedReader.ExtractAll(existing, options));
        EXPECT_EQ(
            ReadTree(existing), (std::map<std::string, std::string>{
                                    {"first.txt", "a"}, {"large.txt", "abc"}}));
    }

    // A zero limit permits empty files.
    {
        const auto archive = MakeArchive(directory.path / "empty.zip", {{"empty.txt", ""}});
        rad::ZipReader emptyReader;
        ASSERT_TRUE(emptyReader.OpenMemory(archive, {.maxEntrySize = 0, .maxTotalSize = 0}));
        ASSERT_TRUE(emptyReader.ExtractAll(directory.path / "empty"));
        EXPECT_TRUE(ReadFile(directory.path / "empty" / "empty.txt").empty());
    }

    // An invalid destination is rejected, and a file cannot serve as one.
    {
        ASSERT_NO_FATAL_FAILURE(ExpectError(reader.ExtractAll({}), std::errc::invalid_argument));
        EXPECT_FALSE(reader.ExtractAll(path));
    }
}

TEST(ZipReader, ExtractAllStaysInsideDestination)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto original = MakeArchive(
        directory.path / "a.zip",
        {{"first.txt", "first"}, {"dir/x.txt", "payload"}, {"f", "file"}});
    const auto outside = std::filesystem::absolute(directory.path / "outside");
    ASSERT_TRUE(std::filesystem::create_directory(outside));

    // Names that would leave the destination fail before anything is extracted; '\' counts
    // as a separator when reading. ZipEntryName covers the rules themselves.
    std::vector<std::string_view> unsafeNames = {"../xx.txt", "..\\xx.txt"};
#if defined(RAD_OS_WINDOWS)
    unsafeNames.push_back("C:/xx.txt");
#endif
    for (const std::string_view name : unsafeNames)
    {
        SCOPED_TRACE(name);
        auto archive = original;
        ASSERT_NO_FATAL_FAILURE(RenameEntry(archive, 1, name));
        rad::ZipReader reader;
        ASSERT_TRUE(reader.OpenMemory(archive));
        const auto destination = directory.path / "escape" / "out";
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination), ZipErrc::UnsafeEntryName));
        EXPECT_FALSE(std::filesystem::exists(directory.path / "escape"));
        // The entry itself remains readable.
        EXPECT_EQ(reader.ReadBytes(reader.Entries()[1]).value().size(), 7U);
    }

    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(original));
    rad::ZipExtractOptions overwrite;
    overwrite.overwrite = true;
    std::error_code error;

    // A link standing in for a directory is not traversed. Creating links may require
    // privileges on Windows; skip these cases when it does.
    {
        const auto destination = directory.path / "linked-directory";
        ASSERT_TRUE(std::filesystem::create_directory(destination));
        std::filesystem::create_directory_symlink(outside, destination / "dir", error);
        if (!error)
        {
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ExtractAll(destination, overwrite), std::errc::not_a_directory));
            EXPECT_TRUE(std::filesystem::is_empty(outside));
            // Entries before the failure are kept.
            EXPECT_EQ(ReadFile(destination / "first.txt"), "first");
        }
    }

    // A link standing in for a file is replaced, never written through, even if its target
    // does not exist yet.
    for (const bool dangling : {false, true})
    {
        SCOPED_TRACE(dangling);
        const auto destination = directory.path / (dangling ? "dangling-file" : "linked-file");
        const auto target = outside / (dangling ? "absent.txt" : "target.txt");
        ASSERT_TRUE(std::filesystem::create_directory(destination));
        if (!dangling)
        {
            ASSERT_NO_FATAL_FAILURE(WriteFile(target, "untouched"));
        }
        std::filesystem::create_symlink(target, destination / "f", error);
        if (!error)
        {
            ASSERT_NO_FATAL_FAILURE(
                ExpectError(reader.ExtractAll(destination), std::errc::file_exists));
            EXPECT_TRUE(std::filesystem::is_symlink(destination / "f"));
            ASSERT_TRUE(reader.ExtractAll(destination, overwrite));
            EXPECT_FALSE(std::filesystem::is_symlink(destination / "f"));
            EXPECT_EQ(ReadFile(destination / "f"), "file");
            if (dangling)
            {
                EXPECT_FALSE(std::filesystem::exists(target));
            }
            else
            {
                EXPECT_EQ(ReadFile(target), "untouched");
            }
        }
    }
}

TEST(ZipReader, ExtractAllLenientOptions)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    auto archive = MakeArchive(
        directory.path / "a.zip",
        {{"first.txt", "first"}, {"dir/x.txt", "payload"}, {"link", "some/target"}, {"abc", ""}});
    ASSERT_NO_FATAL_FAILURE(RenameEntry(archive, 1, "../xx.txt"));
    const auto link = CentralHeader(archive, 2);
    SetField(archive, link + CentralVersionMadeBy + 1, 1, 3);
    SetField(archive, link + CentralExternalAttributes, 4, 0120777U << 16);
    ASSERT_NO_FATAL_FAILURE(RenameEntry(archive, 3, "../"));

    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(archive));
    const auto destination = directory.path / "lenient" / "out";

    // Each option lifts one restriction; the other still applies.
    {
        rad::ZipExtractOptions options;
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination, options), ZipErrc::UnsafeEntryName));
        options.sanitizeEntryNames = true;
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination, options), ZipErrc::Unsupported));
        options.sanitizeEntryNames = false;
        options.extractSymlinksAsFiles = true;
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractAll(destination, options), ZipErrc::UnsafeEntryName));
        EXPECT_FALSE(std::filesystem::exists(directory.path / "lenient"));
    }

    // Together they extract everything inside the destination: the escaping name loses its
    // parent reference, the link becomes a file holding its target, and the entry whose
    // name sanitizes to nothing is skipped.
    {
        rad::ZipExtractOptions options;
        options.sanitizeEntryNames = true;
        options.extractSymlinksAsFiles = true;
        ASSERT_TRUE(reader.ExtractAll(destination, options));
        EXPECT_EQ(
            ReadTree(directory.path / "lenient"), (std::map<std::string, std::string>{
                                                      {"out/", ""},
                                                      {"out/first.txt", "first"},
                                                      {"out/link", "some/target"},
                                                      {"out/xx.txt", "payload"}}));
        EXPECT_FALSE(std::filesystem::is_symlink(destination / "link"));
    }

    // Report the original entry name alongside the sanitized output path.
    {
        ASSERT_TRUE(std::filesystem::remove(destination / "first.txt"));
        const auto result = reader.ExtractAll(
            destination, {.extractSymlinksAsFiles = true, .sanitizeEntryNames = true});
        ASSERT_NO_FATAL_FAILURE(ExpectError(result, std::errc::file_exists));
        EXPECT_EQ(result.error().entryName, "../xx.txt");
        EXPECT_EQ(result.error().path, destination / "xx.txt");
    }
}

TEST(ZipReader, ExtractFile)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto text = CompressibleText(300 * 1000);
    auto archive =
        MakeArchive(directory.path / "a.zip", {{"dir/a.txt", text}, {"b.txt", "B"}, {"empty", ""}});
    const auto destination = directory.path / "renamed.bin";

    rad::ZipReader reader;
    ASSERT_TRUE(reader.OpenMemory(archive));
    const auto& entry = *reader.Find("dir/a.txt");

    // The entry name is ignored; the destination decides where the data goes.
    {
        ASSERT_TRUE(reader.ExtractFile(entry, destination));
        EXPECT_TRUE(ReadFile(destination) == text);
        const auto& other = *reader.Find("b.txt");
        ASSERT_NO_FATAL_FAILURE(
            ExpectError(reader.ExtractFile(other, destination), std::errc::file_exists));
        EXPECT_TRUE(ReadFile(destination) == text);
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.ExtractFile("missing", destination, {.overwrite = true}),
            ZipErrc::EntryNotFound));
        EXPECT_TRUE(ReadFile(destination) == text);
        ASSERT_TRUE(reader.ExtractFile("b.txt", destination, {.overwrite = true}));
        EXPECT_EQ(ReadFile(destination), "B");
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            reader.ExtractFile(entry, directory.path / "missing" / "a.txt"),
            std::errc::no_such_file_or_directory));
    }

    // Limits are checked before modifying the destination, including when overwriting.
    {
        rad::ZipReader limited;
        ASSERT_TRUE(limited.OpenMemory(archive, {.maxEntrySize = text.size() - 1}));
        auto copy = *limited.Find("dir/a.txt");
        copy.uncompressedSize = 0;
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            limited.ExtractFile(copy, destination, {.overwrite = true}),
            ZipErrc::LimitExceeded));
        EXPECT_EQ(ReadFile(destination), "B");
        const auto missing = directory.path / "too-large.bin";
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            limited.ExtractFile("dir/a.txt", missing), ZipErrc::LimitExceeded));
        EXPECT_FALSE(std::filesystem::exists(missing));
        ASSERT_TRUE(limited.OpenMemory(archive, {.maxEntrySize = text.size()}));
        ASSERT_TRUE(limited.ExtractFile("dir/a.txt", destination, {.overwrite = true}));
        EXPECT_EQ(ReadFile(destination), text);
        ASSERT_TRUE(limited.OpenMemory(archive, {.maxEntrySize = 0}));
        ASSERT_TRUE(limited.ExtractFile("empty", destination, {.overwrite = true}));
        EXPECT_TRUE(ReadFile(destination).empty());
    }

    // A symbolic link entry is extracted only on request, as a file holding its target.
    {
        auto linkArchive = MakeArchive(directory.path / "link.zip", {{"link", "some/target"}});
        const auto link = CentralHeader(linkArchive, 0);
        SetField(linkArchive, link + CentralVersionMadeBy + 1, 1, 3);
        SetField(linkArchive, link + CentralExternalAttributes, 4, 0120777U << 16);
        rad::ZipReader linkReader;
        ASSERT_TRUE(linkReader.OpenMemory(linkArchive));
        const auto linkDestination = directory.path / "link.bin";
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            linkReader.ExtractFile(linkReader.Entries()[0], linkDestination),
            ZipErrc::Unsupported));
        EXPECT_FALSE(std::filesystem::exists(linkDestination));
        ASSERT_TRUE(linkReader.ExtractFile(
            linkReader.Entries()[0], linkDestination, {.extractSymlinksAsFiles = true}));
        EXPECT_EQ(ReadFile(linkDestination), "some/target");
    }

    // Failed verification keeps the old contents and leaves no staged or partial file.
    {
        ASSERT_NO_FATAL_FAILURE(WriteFile(destination, "original"));
        const auto before = ReadTree(directory.path);
        auto damaged = archive;
        const auto crc = CentralHeader(damaged, 0) + CentralCrc;
        SetField(damaged, crc, 4, GetField(damaged, crc, 4) ^ 1U);
        rad::ZipReader damagedReader;
        ASSERT_TRUE(damagedReader.OpenMemory(damaged));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            damagedReader.ExtractFile("dir/a.txt", destination, {.overwrite = true}),
            ZipErrc::ChecksumMismatch));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            damagedReader.ExtractFile("dir/a.txt", directory.path / "new.bin"),
            ZipErrc::ChecksumMismatch));
        EXPECT_EQ(ReadTree(directory.path), before);
    }

    // Directory entries have no data to extract.
    {
        ASSERT_TRUE(std::filesystem::create_directories(directory.path / "tree" / "sub"));
        const auto path = directory.path / "tree.zip";
        ASSERT_TRUE(rad::CreateZip(path, directory.path / "tree"));
        rad::ZipReader treeReader;
        ASSERT_TRUE(treeReader.Open(path));
        ASSERT_NE(treeReader.Find("sub/"), nullptr);
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            treeReader.ExtractFile(*treeReader.Find("sub/"), destination),
            std::errc::is_a_directory));
        EXPECT_EQ(ReadFile(destination), "original");
    }
}

TEST(Zip, CreateAndExtract)
{
    const TestDirectory directory;
    ASSERT_TRUE(directory.created);
    const auto source = directory.path / "source";
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "readme.txt", "read me"));
    ASSERT_NO_FATAL_FAILURE(WriteFile(source / "data" / "\xE7\x8C\xAB.bin", RandomText(70000)));
    ASSERT_TRUE(std::filesystem::create_directory(source / "empty"));
    const auto expected = ReadTree(source);

    // A directory round-trips through an archive.
    {
        const auto path = directory.path / "tree.zip";
        ASSERT_TRUE(rad::CreateZip(path, source));
        ASSERT_TRUE(rad::ExtractZip(path, directory.path / "out"));
        EXPECT_EQ(ReadTree(directory.path / "out"), expected);
    }

    // An archive written into its own source excludes itself, however often it is rebuilt.
    {
        const auto path = source / "self.zip";
        ASSERT_TRUE(rad::CreateZip(path, source, {rad::ZipCompression::Store}));
        ASSERT_TRUE(rad::CreateZip(path, source, {rad::ZipCompression::Store}));
        ASSERT_TRUE(rad::ExtractZip(path, directory.path / "self"));
        EXPECT_EQ(ReadTree(directory.path / "self"), expected);
        ASSERT_TRUE(std::filesystem::remove(path));
    }

    // A single file is stored under its own name.
    {
        const auto path = directory.path / "file.zip";
        ASSERT_TRUE(rad::CreateZip(path, source / "readme.txt"));
        rad::ZipReader reader;
        ASSERT_TRUE(reader.Open(path));
        EXPECT_EQ(EntryNames(reader), std::vector<std::string>{"readme.txt"});
        EXPECT_EQ(reader.ReadText("readme.txt").value(), "read me");
    }

    // Failures create nothing.
    {
        const auto path = directory.path / "failed.zip";
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            rad::CreateZip(path, directory.path / "missing"),
            std::errc::no_such_file_or_directory));
        EXPECT_FALSE(std::filesystem::exists(path));
        ASSERT_NO_FATAL_FAILURE(ExpectError(
            rad::ExtractZip(path, directory.path / "nothing"),
            std::errc::no_such_file_or_directory));
        EXPECT_FALSE(std::filesystem::exists(directory.path / "nothing"));
    }
}
