#pragma once

#include <rad/IO/JsonSchema.h>

#include "JsonSchemaPaths.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace rad::detail
{

enum class JsonSchemaKeywordVocabulary
{
    Core,
    Applicator,
    Validation,
    Unevaluated,
};

enum class JsonSchemaChildShape
{
    Unsupported,
    None,
    Schema,
    Array,
    Map,
    Dependencies,
    SchemaOrArray,
};

struct JsonSchemaKeyword
{
    std::string_view name;
    JsonSchemaKeywordVocabulary vocabulary;
    // Draft 7, 2019-09, and 2020-12, respectively.
    std::array<JsonSchemaChildShape, 3> shapes;
    bool retainedBesideDraft7Ref = false;

    [[nodiscard]] JsonSchemaChildShape Shape(JsonSchemaDialect dialect) const;
    // Candidate discovery precedes dialect resolution and needs the union of supported shapes.
    [[nodiscard]] JsonSchemaChildShape CandidateShape() const;
    [[nodiscard]] bool AcceptsChild(JsonSchemaDialect dialect, bool arrayChild) const;
};

// Keep the reference index's traversal order stable for identifier diagnostics.
inline constexpr auto JsonSchemaChildKeywordTable = []
{
    using Vocabulary = JsonSchemaKeywordVocabulary;
    using Shape = JsonSchemaChildShape;
    return std::to_array<JsonSchemaKeyword>({
        {"definitions",
         Vocabulary::Core,
         {Shape::Map, Shape::Unsupported, Shape::Unsupported},
         true},
        {"$defs", Vocabulary::Core, {Shape::Unsupported, Shape::Map, Shape::Map}},
        {"properties", Vocabulary::Applicator, {Shape::Map, Shape::Map, Shape::Map}},
        {"patternProperties", Vocabulary::Applicator, {Shape::Map, Shape::Map, Shape::Map}},
        {"dependencies",
         Vocabulary::Applicator,
         {Shape::Dependencies, Shape::Dependencies, Shape::Dependencies}},
        {"dependentSchemas", Vocabulary::Applicator, {Shape::Unsupported, Shape::Map, Shape::Map}},
        {"additionalProperties",
         Vocabulary::Applicator,
         {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"propertyNames", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"contains", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"not", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"if", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"then", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"else", Vocabulary::Applicator, {Shape::Schema, Shape::Schema, Shape::Schema}},
        {"unevaluatedItems",
         Vocabulary::Unevaluated,
         {Shape::Unsupported, Shape::Schema, Shape::Schema}},
        {"unevaluatedProperties",
         Vocabulary::Unevaluated,
         {Shape::Unsupported, Shape::Schema, Shape::Schema}},
        {"additionalItems",
         Vocabulary::Applicator,
         {Shape::Schema, Shape::Schema, Shape::Unsupported}},
        {"allOf", Vocabulary::Applicator, {Shape::Array, Shape::Array, Shape::Array}},
        {"anyOf", Vocabulary::Applicator, {Shape::Array, Shape::Array, Shape::Array}},
        {"oneOf", Vocabulary::Applicator, {Shape::Array, Shape::Array, Shape::Array}},
        {"prefixItems",
         Vocabulary::Applicator,
         {Shape::Unsupported, Shape::Unsupported, Shape::Array}},
        {"items",
         Vocabulary::Applicator,
         {Shape::SchemaOrArray, Shape::SchemaOrArray, Shape::Schema}},
    });
}();

inline constexpr auto JsonSchemaLeafKeywordTable = []
{
    using Vocabulary = JsonSchemaKeywordVocabulary;
    using Shape = JsonSchemaChildShape;
    return std::to_array<JsonSchemaKeyword>({
        {"$id", Vocabulary::Core, {Shape::None, Shape::None, Shape::None}},
        {"$schema", Vocabulary::Core, {Shape::None, Shape::None, Shape::None}},
        {"$ref", Vocabulary::Core, {Shape::None, Shape::None, Shape::None}},
        {"$anchor", Vocabulary::Core, {Shape::Unsupported, Shape::None, Shape::None}},
        {"$vocabulary", Vocabulary::Core, {Shape::Unsupported, Shape::None, Shape::None}},
        {"$recursiveRef", Vocabulary::Core, {Shape::Unsupported, Shape::None, Shape::Unsupported}},
        {"$recursiveAnchor",
         Vocabulary::Core,
         {Shape::Unsupported, Shape::None, Shape::Unsupported}},
        {"$dynamicRef", Vocabulary::Core, {Shape::Unsupported, Shape::Unsupported, Shape::None}},
        {"$dynamicAnchor", Vocabulary::Core, {Shape::Unsupported, Shape::Unsupported, Shape::None}},
        {"type", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"enum", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"const", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"multipleOf", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"minimum", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"maximum", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"exclusiveMinimum", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"exclusiveMaximum", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"minLength", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"maxLength", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"pattern", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"minProperties", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"maxProperties", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"required", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"minItems", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"maxItems", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"uniqueItems", Vocabulary::Validation, {Shape::None, Shape::None, Shape::None}},
        {"dependentRequired",
         Vocabulary::Validation,
         {Shape::Unsupported, Shape::None, Shape::None}},
        {"minContains", Vocabulary::Validation, {Shape::Unsupported, Shape::None, Shape::None}},
        {"maxContains", Vocabulary::Validation, {Shape::Unsupported, Shape::None, Shape::None}},
    });
}();

// One bit per known keyword, in table order.
using JsonSchemaKeywordMask = std::uint64_t;
static_assert(JsonSchemaChildKeywordTable.size() + JsonSchemaLeafKeywordTable.size() <= 64);

// Zero for names outside the keyword tables.
[[nodiscard]] constexpr JsonSchemaKeywordMask JsonSchemaKeywordBit(std::string_view name) noexcept
{
    JsonSchemaKeywordMask bit = 1;
    for (const auto& keyword : JsonSchemaChildKeywordTable)
    {
        if (keyword.name == name)
        {
            return bit;
        }
        bit <<= 1;
    }
    for (const auto& keyword : JsonSchemaLeafKeywordTable)
    {
        if (keyword.name == name)
        {
            return bit;
        }
        bit <<= 1;
    }
    return 0;
}

// Not constexpr: reaching this call during constant evaluation rejects the keyword name.
void RejectUnknownJsonSchemaKeyword();

// A keyword literal whose mask bit is resolved during compilation of the calling code.
struct JsonSchemaKeywordName
{
    std::string_view name;
    JsonSchemaKeywordMask bit;

    consteval JsonSchemaKeywordName(const char* text) :
        name(text),
        bit(JsonSchemaKeywordBit(name))
    {
        if (bit == 0)
        {
            RejectUnknownJsonSchemaKeyword();
        }
    }
};

[[nodiscard]] const JsonSchemaKeyword* FindJsonSchemaKeyword(std::string_view name);
// Runtime counterpart of JsonSchemaKeywordBit.
[[nodiscard]] JsonSchemaKeywordMask FindJsonSchemaKeywordBit(std::string_view name);
[[nodiscard]] std::span<const JsonSchemaKeyword> JsonSchemaChildKeywords();

template <typename Visitor>
void ForEachJsonSchemaChild(const JsonValue& value, std::string_view path,
                            JsonSchemaChildShape shape, Visitor visitor)
{
    if (shape == JsonSchemaChildShape::SchemaOrArray)
    {
        shape = value.is_array() ? JsonSchemaChildShape::Array : JsonSchemaChildShape::Schema;
    }
    if (shape == JsonSchemaChildShape::Schema)
    {
        visitor(value, std::string(path), false);
    }
    else if (shape == JsonSchemaChildShape::Array && value.is_array())
    {
        const auto& array = value.as_array();
        for (std::size_t index = 0; index < array.size(); ++index)
        {
            visitor(array[index], ChildPath(path, std::to_string(index)), true);
        }
    }
    else if ((shape == JsonSchemaChildShape::Map || shape == JsonSchemaChildShape::Dependencies) &&
             value.is_object())
    {
        for (const auto& member : value.as_object())
        {
            if (shape != JsonSchemaChildShape::Dependencies || !member.value().is_array())
            {
                visitor(member.value(), ChildPath(path, member.key()), false);
            }
        }
    }
}

} // namespace rad::detail
