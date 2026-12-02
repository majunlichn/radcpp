#include "JsonSchemaKeywords.h"

#include <algorithm>
#include <iterator>

namespace rad::detail
{
namespace
{

struct LookupEntry
{
    const JsonSchemaKeyword* keyword;
    JsonSchemaKeywordMask bit;
};

constexpr auto Lookup = []
{
    std::array<LookupEntry, JsonSchemaChildKeywordTable.size() + JsonSchemaLeafKeywordTable.size()>
        result{};
    std::size_t index = 0;
    for (const auto& keyword : JsonSchemaChildKeywordTable)
    {
        result[index++] = {&keyword, JsonSchemaKeywordBit(keyword.name)};
    }
    for (const auto& keyword : JsonSchemaLeafKeywordTable)
    {
        result[index++] = {&keyword, JsonSchemaKeywordBit(keyword.name)};
    }
    std::sort(result.begin(), result.end(), [](const auto& left, const auto& right)
              { return left.keyword->name < right.keyword->name; });
    return result;
}();

[[nodiscard]] const LookupEntry* FindLookupEntry(std::string_view name)
{
    const auto found = std::lower_bound(Lookup.begin(), Lookup.end(), name,
                                        [](const auto& entry, std::string_view value)
                                        { return entry.keyword->name < value; });
    return found != Lookup.end() && found->keyword->name == name ? &*found : nullptr;
}

} // namespace

JsonSchemaChildShape JsonSchemaKeyword::Shape(JsonSchemaDialect dialect) const
{
    switch (dialect)
    {
    case JsonSchemaDialect::Draft7:
        return shapes[0];
    case JsonSchemaDialect::Draft2019_09:
        return shapes[1];
    case JsonSchemaDialect::Draft2020_12:
        return shapes[2];
    }
    return JsonSchemaChildShape::Unsupported;
}

JsonSchemaChildShape JsonSchemaKeyword::CandidateShape() const
{
    auto result = JsonSchemaChildShape::Unsupported;
    for (const auto shape : shapes)
    {
        if (shape == JsonSchemaChildShape::SchemaOrArray)
        {
            return shape;
        }
        if (shape != JsonSchemaChildShape::Unsupported)
        {
            result = shape;
        }
    }
    return result;
}

bool JsonSchemaKeyword::AcceptsChild(JsonSchemaDialect dialect, bool arrayChild) const
{
    const auto shape = Shape(dialect);
    if (arrayChild)
    {
        return shape == JsonSchemaChildShape::Array || shape == JsonSchemaChildShape::SchemaOrArray;
    }
    return shape == JsonSchemaChildShape::Schema || shape == JsonSchemaChildShape::SchemaOrArray ||
           shape == JsonSchemaChildShape::Map || shape == JsonSchemaChildShape::Dependencies;
}

const JsonSchemaKeyword* FindJsonSchemaKeyword(std::string_view name)
{
    const auto* entry = FindLookupEntry(name);
    return entry != nullptr ? entry->keyword : nullptr;
}

JsonSchemaKeywordMask FindJsonSchemaKeywordBit(std::string_view name)
{
    const auto* entry = FindLookupEntry(name);
    return entry != nullptr ? entry->bit : 0;
}

std::span<const JsonSchemaKeyword> JsonSchemaChildKeywords()
{
    return JsonSchemaChildKeywordTable;
}

} // namespace rad::detail
