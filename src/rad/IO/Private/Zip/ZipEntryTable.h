#pragma once

#include <rad/IO/Zip.h>

#include <boost/container_hash/hash.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include <functional>

namespace rad::detail
{

struct ZipNameHash
{
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view value) const noexcept
    {
        return boost::hash<std::string_view>()(value);
    }
};

// The writer discards the table after any failed modification.
class ZipEntryTable
{
public:
    explicit ZipEntryTable(ZipWriteMode mode) noexcept : m_append(mode == ZipWriteMode::Append) {}

    [[nodiscard]] ZipResult<void> Load(Span<const ZipEntry> entries);
    [[nodiscard]] static Result<void> ValidateName(
        std::string_view name, bool isDirectory) noexcept;
    [[nodiscard]] bool Contains(std::string_view name) const noexcept;
    // Takes a validated name without a trailing slash. False means an existing directory.
    [[nodiscard]] Result<bool> Reserve(
        std::string_view name, bool isDirectory, bool replace = false);
    [[nodiscard]] Result<void> Remove(std::string_view name);

    // Records index the original directory followed by staged writes. Replacements keep
    // their slot; removals leave a gap. Append writes in place and needs no order vector.
    static constexpr std::size_t Removed = std::numeric_limits<std::size_t>::max();
    [[nodiscard]] Span<const std::size_t> Order() const noexcept { return m_order; }
    [[nodiscard]] bool Changed() const noexcept { return m_changed; }
    [[nodiscard]] bool NeedsRebuild() const noexcept;

private:
    enum class NameKind
    {
        File,
        ImpliedDirectory,
        Directory,
    };

    struct Name
    {
        NameKind kind;
        std::size_t descendants = 0;
        std::size_t position = 0;
    };

    boost::unordered_flat_map<std::string, Name, ZipNameHash, std::equal_to<>> m_names;
    std::vector<std::size_t> m_order;
    std::size_t m_originalCount = 0;
    std::size_t m_nextRecord = 0;
    bool m_append;
    bool m_changed = false;
    bool m_hasObsoleteWrites = false;
}; // class ZipEntryTable

} // namespace rad::detail
