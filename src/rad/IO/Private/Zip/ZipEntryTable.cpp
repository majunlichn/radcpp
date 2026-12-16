#include "ZipEntryTable.h"

#include "ZipEntryName.h"
#include "ZipError.h"

#include <rad/Core/Unicode.h>

namespace rad::detail
{

ZipResult<void> ZipEntryTable::Load(Span<const ZipEntry> entries)
{
    m_names.reserve(entries.size());
    if (!m_append)
    {
        m_order.reserve(entries.size());
    }
    for (const auto& entry : entries)
    {
        if (entry.isSymlink || entry.isEncrypted || !entry.compression)
        {
            return Failure(MakeZipError(ZipErrc::Unsupported, entry.name));
        }
        std::string_view name = entry.name;
        if (entry.isDirectory && name.ends_with('/'))
        {
            name.remove_suffix(1);
        }
        if (auto valid = ValidateName(name, entry.isDirectory); !valid)
        {
            return Failure(MakeZipError(valid.error(), entry.name));
        }
        const auto reserved = Reserve(name, entry.isDirectory);
        if (!reserved)
        {
            return Failure(MakeZipError(reserved.error(), entry.name));
        }
        if (!reserved.value())
        {
            return Failure(MakeZipError(ZipErrc::DuplicateEntry, entry.name));
        }
    }
    m_originalCount = entries.size();
    m_changed = false;
    return Success();
}

Result<void> ZipEntryTable::ValidateName(std::string_view name, bool isDirectory) noexcept
{
    if (!IsValidUtf8(name))
    {
        return Failure(std::errc::illegal_byte_sequence);
    }
    if (name.ends_with('/') || !IsSafeZipEntryName(name, /*windowsRules=*/false))
    {
        return Failure(make_error_code(ZipErrc::UnsafeEntryName));
    }
    // Leave room for the '/' of a directory entry.
    if (name.size() > UINT16_MAX || (isDirectory && name.size() == UINT16_MAX))
    {
        return Failure(std::errc::filename_too_long);
    }
    return Success();
}

bool ZipEntryTable::Contains(std::string_view name) const noexcept
{
    const bool directory = name.ends_with('/');
    if (directory)
    {
        name.remove_suffix(1);
    }
    const auto found = m_names.find(name);
    return found != m_names.end() &&
           (found->second.kind == NameKind::Directory ||
            (!directory && found->second.kind == NameKind::File));
}

Result<bool> ZipEntryTable::Reserve(std::string_view name, bool isDirectory, bool replace)
{
    if (m_append && replace)
    {
        return Failure(std::errc::operation_not_supported);
    }
    const auto kind = isDirectory ? NameKind::Directory : NameKind::File;
    auto [found, inserted] = m_names.try_emplace(std::string(name), Name{kind});
    if (!inserted)
    {
        auto& current = found->second;
        if (isDirectory && current.kind == NameKind::Directory)
        {
            return Success(false);
        }
        if (replace && !isDirectory && current.kind == NameKind::File)
        {
            auto& record = m_order[current.position];
            m_hasObsoleteWrites |= record >= m_originalCount;
            record = m_nextRecord++;
            m_changed = true;
            return Success(true);
        }
        if (!isDirectory || current.kind != NameKind::ImpliedDirectory)
        {
            return Failure(make_error_code(ZipErrc::DuplicateEntry));
        }
        current.kind = kind;
    }
    if (!m_append)
    {
        found->second.position = m_order.size();
        m_order.push_back(m_nextRecord++);
    }
    for (auto end = name.find('/'); end != std::string_view::npos; end = name.find('/', end + 1))
    {
        const auto parent = name.substr(0, end);
        auto it = m_names.find(parent);
        if (it == m_names.end())
        {
            it = m_names.emplace(parent, Name{NameKind::ImpliedDirectory}).first;
        }
        else if (it->second.kind == NameKind::File)
        {
            return Failure(make_error_code(ZipErrc::DuplicateEntry));
        }
        ++it->second.descendants;
    }
    m_changed = true;
    return Success(true);
}

Result<void> ZipEntryTable::Remove(std::string_view name)
{
    if (m_append)
    {
        return Failure(std::errc::operation_not_supported);
    }
    const bool directory = name.ends_with('/');
    if (directory)
    {
        name.remove_suffix(1);
    }
    if (auto valid = ValidateName(name, directory); !valid)
    {
        return valid;
    }
    const auto found = m_names.find(name);
    if (found == m_names.end() || (directory && found->second.kind == NameKind::File))
    {
        return Failure(make_error_code(ZipErrc::EntryNotFound));
    }
    if (found->second.descendants != 0)
    {
        return Failure(std::errc::directory_not_empty);
    }
    m_changed = true;
    auto& record = m_order[found->second.position];
    m_hasObsoleteWrites |= record >= m_originalCount;
    record = Removed;
    m_names.erase(found);
    for (auto end = name.find('/'); end != std::string_view::npos; end = name.find('/', end + 1))
    {
        const auto parent = m_names.find(name.substr(0, end));
        if (--parent->second.descendants == 0 && parent->second.kind == NameKind::ImpliedDirectory)
        {
            m_names.erase(parent);
        }
    }
    return Success();
}

bool ZipEntryTable::NeedsRebuild() const noexcept
{
    return m_hasObsoleteWrites || (m_originalCount != 0 && m_nextRecord > m_originalCount);
}

} // namespace rad::detail
