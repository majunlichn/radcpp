#include <rad/IO/JsonSchema.h>

#include "Private/JsonSchema/JsonSchemaKeywords.h"
#include "Private/JsonSchema/JsonSchemaRegex.h"
#include "Private/JsonSchema/JsonSchemaReferences.h"
#include "Private/JsonSchema/JsonSchemaVocabularies.h"
#include "Private/JsonSchema/JsonSchemaValues.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <numeric>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <compare>

namespace rad
{
namespace
{

[[nodiscard]] std::string_view ToStringView(const JsonString& value) noexcept
{
    return {value.data(), value.size()};
}

using detail::AsNumber;
using detail::ChildPath;
using detail::CompareNumbers;
using detail::FindDuplicateIndex;
using detail::IsNumber;
using detail::JsonSchemaEqual;

[[nodiscard]] bool IsInteger(const JsonValue& value) noexcept
{
    if (value.is_int64() || value.is_uint64())
    {
        return true;
    }
    return value.is_double() && std::isfinite(value.as_double()) &&
           std::trunc(value.as_double()) == value.as_double();
}

template <typename OnNumberError, typename OnArrayLimit, typename OnObjectLimit>
[[nodiscard]] bool CheckFiniteNumbers(
    const JsonValue& root, OnNumberError onNumberError, OnArrayLimit onArrayLimit,
    OnObjectLimit onObjectLimit, std::size_t maxArrayItems, std::size_t maxObjectProperties)
{
    struct Frame
    {
        const JsonValue* value;
        std::size_t next = 0;
    };
    std::vector<Frame> frames;
    const JsonValue* value = &root;
    bool finite = true;
    const auto path = [&frames]
    {
        std::string result;
        for (const auto& frame : frames)
        {
            const auto index = frame.next - 1;
            if (frame.value->is_array())
            {
                detail::AppendPathToken(result, std::to_string(index));
            }
            else
            {
                detail::AppendPathToken(
                    result, (frame.value->as_object().begin() + index)->key());
            }
        }
        return result;
    };
    for (;;)
    {
        if (value->is_array() && value->as_array().size() > maxArrayItems)
        {
            onArrayLimit(path());
            return false;
        }
        if (value->is_object() && value->as_object().size() > maxObjectProperties)
        {
            onObjectLimit(path());
            return false;
        }
        if (value->is_double() && !std::isfinite(value->as_double()))
        {
            finite = false;
            if (!onNumberError(path()))
            {
                return false;
            }
        }
        if ((value->is_array() && !value->as_array().empty()) ||
            (value->is_object() && !value->as_object().empty()))
        {
            frames.push_back({value});
        }
        while (!frames.empty())
        {
            auto& frame = frames.back();
            if (frame.value->is_array())
            {
                const auto& array = frame.value->as_array();
                if (frame.next < array.size())
                {
                    value = &array[frame.next++];
                    break;
                }
            }
            else
            {
                const auto& object = frame.value->as_object();
                if (frame.next < object.size())
                {
                    value = &(object.begin() + frame.next++)->value();
                    break;
                }
            }
            frames.pop_back();
        }
        if (frames.empty())
        {
            return finite;
        }
    }
}

[[nodiscard]] std::uint64_t IntegerMagnitude(const JsonValue& value) noexcept
{
    if (value.is_uint64())
    {
        return value.as_uint64();
    }
    const auto integer = value.as_int64();
    if (integer >= 0)
    {
        return static_cast<std::uint64_t>(integer);
    }
    return static_cast<std::uint64_t>(-(integer + 1)) + 1;
}

using DecimalNumber = detail::JsonSchemaDecimalNumber;

[[nodiscard]] Result<DecimalNumber, std::string> AsDecimal(const JsonValue& value)
{
    if (!value.is_double())
    {
        auto coefficient = IntegerMagnitude(value);
        int exponent = 0;
        while (coefficient != 0 && coefficient % 10 == 0)
        {
            coefficient /= 10;
            ++exponent;
        }
        return Success(DecimalNumber{coefficient, exponent});
    }

    std::array<char, 64> buffer;
    const auto [end, error] = std::to_chars(
        buffer.data(), buffer.data() + buffer.size(), std::fabs(value.as_double()),
        std::chars_format::general);
    if (error != std::errc{})
    {
        return Failure(std::string("unable to convert number to a round-trip decimal"));
    }
    const std::string_view text(buffer.data(), static_cast<std::size_t>(end - buffer.data()));
    const auto exponentStart = text.find_first_of("eE");
    const auto mantissa = text.substr(0, exponentStart);
    int exponent = 0;
    if (exponentStart != std::string_view::npos)
    {
        auto exponentText = text.substr(exponentStart + 1);
        if (exponentText.starts_with('+'))
        {
            exponentText.remove_prefix(1);
        }
        const auto [next, exponentError] = std::from_chars(
            exponentText.data(), exponentText.data() + exponentText.size(), exponent);
        if (exponentError != std::errc{} || next != exponentText.data() + exponentText.size())
        {
            return Failure(std::string("unable to decode round-trip decimal exponent"));
        }
    }
    const auto point = mantissa.find('.');
    if (point != std::string_view::npos)
    {
        exponent -= static_cast<int>(mantissa.size() - point - 1);
    }
    std::array<char, 64> digits;
    std::size_t count = 0;
    for (const char c : mantissa)
    {
        if (c != '.')
        {
            digits[count++] = c;
        }
    }
    while (count != 0 && digits[count - 1] == '0')
    {
        --count;
        ++exponent;
    }
    if (count == 0)
    {
        return Success(DecimalNumber{0, 0});
    }
    std::uint64_t coefficient = 0;
    const auto [next, coefficientError] =
        std::from_chars(digits.data(), digits.data() + count, coefficient);
    if (coefficientError != std::errc{} || next != digits.data() + count)
    {
        return Failure(std::string("unable to decode round-trip decimal coefficient"));
    }
    return Success(DecimalNumber{coefficient, exponent});
}

[[nodiscard]] bool IsDecimalMultiple(DecimalNumber value, DecimalNumber divisor) noexcept
{
    if (value.coefficient == 0)
    {
        return true;
    }
    const auto common = std::gcd(value.coefficient, divisor.coefficient);
    auto numerator = value.coefficient / common;
    auto denominator = divisor.coefficient / common;
    int power = value.exponent - divisor.exponent;
    if (power < 0)
    {
        if (denominator != 1)
        {
            return false;
        }
        while (power < 0)
        {
            if (numerator % 10 != 0)
            {
                return false;
            }
            numerator /= 10;
            ++power;
        }
        return true;
    }

    // The reduced denominator must divide 10^power, whose only prime factors are 2 and 5.
    int twos = 0;
    int fives = 0;
    while (denominator % 2 == 0)
    {
        denominator /= 2;
        ++twos;
    }
    while (denominator % 5 == 0)
    {
        denominator /= 5;
        ++fives;
    }
    return denominator == 1 && twos <= power && fives <= power;
}

[[nodiscard]] std::size_t Utf8CodePointCount(std::string_view value) noexcept
{
    return static_cast<std::size_t>(std::count_if(
        value.begin(), value.end(),
        [](const unsigned char character) { return (character & 0xc0U) != 0x80U; }));
}

template <typename OnNumberError>
[[nodiscard]] bool CheckFiniteNumbers(const JsonValue& root, OnNumberError onNumberError)
{
    return CheckFiniteNumbers(
        root, std::move(onNumberError), [](std::string_view) {}, [](std::string_view) {},
        std::numeric_limits<std::size_t>::max(),
        std::numeric_limits<std::size_t>::max());
}

[[nodiscard]] bool IsNonNegativeInteger(const JsonValue& value) noexcept
{
    return IsInteger(value) && AsNumber(value) >= 0;
}

using JsonSchemaTypeMask = std::uint8_t;

// Zero for unknown type names.
[[nodiscard]] constexpr JsonSchemaTypeMask TypeBit(std::string_view type) noexcept
{
    constexpr std::string_view names[] = {"null",   "boolean", "object", "array",
                                          "number", "integer", "string"};
    for (std::size_t index = 0; index < std::size(names); ++index)
    {
        if (names[index] == type)
        {
            return static_cast<JsonSchemaTypeMask>(1U << index);
        }
    }
    return 0;
}

// The types named by a type keyword. Values that are not known type names add nothing.
[[nodiscard]] JsonSchemaTypeMask TypeMask(const JsonValue& type) noexcept
{
    if (type.is_string())
    {
        return TypeBit(ToStringView(type.as_string()));
    }
    JsonSchemaTypeMask mask = 0;
    if (type.is_array())
    {
        for (const auto& candidate : type.as_array())
        {
            if (candidate.is_string())
            {
                mask |= TypeBit(ToStringView(candidate.as_string()));
            }
        }
    }
    return mask;
}

// Every type name that the instance satisfies; an integral number is also an integer.
[[nodiscard]] JsonSchemaTypeMask InstanceTypes(const JsonValue& instance) noexcept
{
    constexpr JsonSchemaTypeMask number = TypeBit("number");
    constexpr auto integer = static_cast<JsonSchemaTypeMask>(number | TypeBit("integer"));
    if (IsNumber(instance))
    {
        return IsInteger(instance) ? integer : number;
    }
    if (instance.is_string())
    {
        return TypeBit("string");
    }
    if (instance.is_object())
    {
        return TypeBit("object");
    }
    if (instance.is_array())
    {
        return TypeBit("array");
    }
    return instance.is_bool() ? TypeBit("boolean") : TypeBit("null");
}

[[nodiscard]] bool IsKnownType(std::string_view type) noexcept
{
    return TypeBit(type) != 0;
}

using Keyword = detail::JsonSchemaKeywordName;

[[nodiscard]] detail::JsonSchemaKeywordMask EnabledKeywords(
    const JsonObject& object, const detail::JsonSchemaVocabularyProfile& profile)
{
    detail::JsonSchemaKeywordMask keywordMask = 0;
    for (const auto& member : object)
    {
        const auto bit = detail::FindJsonSchemaKeywordBit(member.key());
        if (bit != 0 && profile.IsKeywordEnabled(member.key()))
        {
            keywordMask |= bit;
        }
    }
    return keywordMask;
}

// A schema, one of its keywords, or one entry below that keyword. Every part is borrowed, and
// the path is rendered only for diagnostics and path-keyed lookups.
struct SchemaLocation
{
    enum class Entry
    {
        None,
        Key,
        Index,
    };

    std::string_view schemaPath;
    std::string_view keyword;
    std::string_view key;
    std::size_t index = 0;
    Entry entry = Entry::None;

    [[nodiscard]] SchemaLocation Key(std::string_view name) const noexcept
    {
        return {schemaPath, keyword, name, 0, Entry::Key};
    }

    [[nodiscard]] SchemaLocation Index(std::size_t entryIndex) const noexcept
    {
        return {schemaPath, keyword, {}, entryIndex, Entry::Index};
    }

    [[nodiscard]] std::string Path() const
    {
        if (keyword.empty())
        {
            return std::string(schemaPath);
        }
        auto path = detail::ChildPath(schemaPath, keyword);
        if (entry == Entry::Key)
        {
            detail::AppendPathToken(path, key);
        }
        else if (entry == Entry::Index)
        {
            detail::AppendPathToken(path, std::to_string(index));
        }
        return path;
    }
}; // struct SchemaLocation

// Looks up only keywords that are present and enabled, so absent ones cost a bit test.
class JsonSchemaKeywords
{
public:
    JsonSchemaKeywords(
        const JsonObject& object, detail::JsonSchemaKeywordMask mask,
        const std::string* path = nullptr) :
        m_object(object),
        m_mask(mask),
        m_path(path)
    {
    }

    [[nodiscard]] SchemaLocation Location() const noexcept { return {Path()}; }

    [[nodiscard]] SchemaLocation Location(Keyword keyword) const noexcept
    {
        return {Path(), keyword.name};
    }

    [[nodiscard]] const JsonValue* if_contains(Keyword keyword) const
    {
        return contains(keyword) ? m_object.if_contains(keyword.name) : nullptr;
    }

    [[nodiscard]] bool contains(Keyword keyword) const noexcept
    {
        return (m_mask & keyword.bit) != 0;
    }

private:
    [[nodiscard]] std::string_view Path() const noexcept
    {
        return m_path != nullptr ? std::string_view(*m_path) : std::string_view();
    }

    const JsonObject& m_object;
    detail::JsonSchemaKeywordMask m_mask;
    // Read only when a location is requested, which keeps successful evaluation off the string.
    const std::string* m_path;
}; // class JsonSchemaKeywords

struct ReferenceTarget
{
    const JsonValue* schema;
    // Borrows from the compiled reference index, including anchor and resource paths.
    std::string_view path;
};

[[nodiscard]] JsonSchemaCompileError MakeSchemaCompileError(
    const detail::JsonSchemaReferences& references, std::string_view schemaPath,
    std::string message,
    JsonSchemaCompileErrorCode code = JsonSchemaCompileErrorCode::InvalidSchema)
{
    return {
        code, references.SchemaUri(schemaPath), references.SchemaPath(schemaPath),
        std::move(message)};
}

template <typename SelectTarget>
[[nodiscard]] Result<ReferenceTarget, JsonSchemaCompileError> ResolveSchemaReference(
    const JsonValue& reference, const std::vector<Ref<const JsonDocument>>& documents,
    const detail::JsonSchemaReferences& references, std::string_view schemaPath,
    std::string_view keyword, SelectTarget selectTarget)
{
    if (!reference.is_string())
    {
        return Failure(MakeSchemaCompileError(
            references, schemaPath, std::string(keyword) + " must be a string"));
    }
    const auto* resolution = references.Find(schemaPath);
    if (resolution != nullptr && !*resolution)
    {
        return Failure(resolution->error());
    }
    const auto* targetPath = resolution ? selectTarget(resolution->value()) : nullptr;
    const JsonValue* target = nullptr;
    if (targetPath != nullptr)
    {
        const auto& resolved = resolution->value();
        target = targetPath == &resolved.path ? resolved.schema
                                              : detail::FindJsonSchemaValue(documents, *targetPath);
    }
    if (target == nullptr)
    {
        return Failure(MakeSchemaCompileError(
            references, schemaPath, "compiled " + std::string(keyword) + " target does not exist"));
    }
    return Success(ReferenceTarget{target, *targetPath});
}

class JsonSchemaCompiler
{
public:
    JsonSchemaCompiler(detail::JsonSchemaReferences& references, std::size_t maxDepth) :
        m_dialect(references.Dialect()),
        m_maxDepth(maxDepth),
        m_rootSchema(references.Documents()),
        m_references(references)
    {
    }

    [[nodiscard]] Result<detail::JsonSchemaReferences::Patterns, JsonSchemaCompileError>
    CheckSchema(const JsonValue& schema)
    {
        ValidateSchemaDefinition(schema, "/0", 0);
        if (m_compileError)
        {
            return Failure(std::move(*m_compileError));
        }
        return Success(std::move(m_patterns));
    }

    [[nodiscard]] detail::JsonSchemaReferences::EvaluationRequirements Requirements() const noexcept
    {
        return m_evaluationRequirements;
    }

    [[nodiscard]] detail::JsonSchemaReferences::Divisors TakeDivisors()
    {
        return std::move(m_divisors);
    }

    [[nodiscard]] detail::JsonSchemaReferences::SchemaNodes TakeSchemaNodes()
    {
        return std::move(m_schemaNodes);
    }

private:
    [[nodiscard]] std::optional<ReferenceTarget> ResolveReference(
        const JsonValue& reference, std::string_view schemaPath, std::string_view keyword = "$ref")
    {
        auto target = ResolveSchemaReference(
            reference, m_rootSchema, m_references, schemaPath, keyword,
            [](const detail::JsonSchemaReferences::Target& resolution)
            { return &resolution.path; });
        if (!target)
        {
            if (!m_compileError)
            {
                m_compileError = std::move(target.error());
            }
            return std::nullopt;
        }
        return std::move(target.value());
    }

    void AddError(
        std::string_view schemaPath, std::string message,
        JsonSchemaCompileErrorCode code = JsonSchemaCompileErrorCode::InvalidSchema)
    {
        if (!m_compileError)
        {
            m_compileError =
                MakeSchemaCompileError(m_references, schemaPath, std::move(message), code);
        }
    }

    void CheckPattern(const JsonValue& owner, std::string_view pattern, std::string_view schemaPath)
    {
        if (m_patterns.contains(&owner))
        {
            return;
        }
        auto expression = detail::JsonSchemaRegex::Compile(pattern);
        if (!expression)
        {
            AddError(schemaPath, expression.error().message);
            return;
        }
        m_patterns.emplace(&owner, std::move(expression.value()));
    }

    void ValidateVocabulary(const JsonSchemaKeywords& schema, std::string_view schemaPath)
    {
        if (m_dialect == JsonSchemaDialect::Draft7)
        {
            return;
        }
        const auto* vocabulary = schema.if_contains("$vocabulary");
        if (vocabulary == nullptr)
        {
            return;
        }
        const auto parsed = detail::ParseJsonSchemaVocabularies(*vocabulary, m_dialect);
        if (!parsed)
        {
            const auto& error = parsed.error();
            const auto path = ChildPath(schemaPath, "$vocabulary") + error.path;
            if (error.kind == detail::JsonSchemaVocabularyErrorKind::UnsupportedRequired)
            {
                AddError(
                    path, "required vocabulary is not supported: " + error.message,
                    JsonSchemaCompileErrorCode::UnsupportedFeature);
            }
            else
            {
                AddError(path, error.message);
            }
        }
    }

    using SchemaNode = detail::JsonSchemaReferences::SchemaNode;

    [[nodiscard]] const detail::JsonSchemaReferences::IndexedSchema* FindIndexedSchema(
        std::string_view schemaPath)
    {
        const auto* indexed = m_references.FindIndexedSchema(schemaPath);
        if (indexed == nullptr)
        {
            AddError(schemaPath, "compiled schema vocabulary profile does not exist");
        }
        return indexed;
    }

    // Kept out of ValidateSchemaDefinition so that its recursive frame stays small.
    void AddSchemaNode(
        const JsonValue& schema, const JsonSchemaKeywords& object, const std::string& schemaPath,
        detail::JsonSchemaKeywordMask keywordMask)
    {
        SchemaNode node{&schemaPath, keywordMask};
        if (object.contains("$ref"))
        {
            node.reference = m_references.Find(ChildPath(schemaPath, "$ref"));
        }
        if (m_dialect == JsonSchemaDialect::Draft2019_09 && object.contains("$recursiveRef"))
        {
            node.dynamicReference = m_references.Find(ChildPath(schemaPath, "$recursiveRef"));
        }
        else if (m_dialect == JsonSchemaDialect::Draft2020_12 && object.contains("$dynamicRef"))
        {
            node.dynamicReference = m_references.Find(ChildPath(schemaPath, "$dynamicRef"));
        }
        if (const auto* type = object.if_contains("type"))
        {
            node.types = TypeMask(*type);
        }
        m_schemaNodes.emplace(&schema, node);
    }

    void CheckRecursiveRoot(const std::string& resource, std::size_t depth)
    {
        const auto* root = detail::FindJsonSchemaValue(m_rootSchema, resource);
        // An already checked root must not be charged the depth of this second visit.
        if (root != nullptr && !m_checkedSchemas.contains(root))
        {
            ValidateSchemaDefinition(*root, resource, depth);
        }
    }

    void ValidateSchemaDefinition(
        const JsonValue& schema, std::string_view schemaPath, std::size_t depth)
    {
        if (m_compileError)
        {
            return;
        }
        if (const auto* error = m_references.ProfileError(schemaPath))
        {
            m_compileError = *error;
            return;
        }
        if (depth > m_maxDepth)
        {
            AddError(
                schemaPath, "maximum schema depth exceeded",
                JsonSchemaCompileErrorCode::DepthLimitExceeded);
            return;
        }
        if (schema.is_bool())
        {
            if (const auto* indexed = FindIndexedSchema(schemaPath))
            {
                m_schemaNodes.emplace(&schema, SchemaNode{&indexed->first, 0});
            }
            return;
        }
        if (!schema.is_object())
        {
            AddError(schemaPath, "schema must be an object or boolean");
            return;
        }
        if (!m_checkedSchemas.insert(&schema).second)
        {
            return;
        }

        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            const auto* resource = m_references.Resource(schemaPath);
            if (resource == nullptr)
            {
                AddError(schemaPath, "compiled schema resource does not exist");
                return;
            }
            if (std::find(m_checkedResources.begin(), m_checkedResources.end(), *resource) ==
                m_checkedResources.end())
            {
                m_checkedResources.push_back(*resource);
                if (m_dialect == JsonSchemaDialect::Draft2019_09)
                {
                    // Only a recursive reference can rebind to an anchored resource root that
                    // no reference targets statically.
                    if (m_references.HasRecursiveAnchor(*resource))
                    {
                        if (m_hasRecursiveRebinding)
                        {
                            CheckRecursiveRoot(*resource, depth + 1);
                        }
                        else
                        {
                            m_uncheckedRecursiveRoots.push_back(resource);
                        }
                    }
                }
                else if (const auto* anchors = m_references.DynamicAnchors(*resource))
                {
                    // Dynamic references can reach anchors outside the static validation path.
                    for (const auto& [name, path] : *anchors)
                    {
                        const auto* target = detail::FindJsonSchemaValue(m_rootSchema, path);
                        if (target == nullptr)
                        {
                            AddError(path, "compiled dynamic anchor does not exist");
                            return;
                        }
                        ValidateSchemaDefinition(*target, path, depth + 1);
                    }
                }
            }
        }
        const auto* indexed = FindIndexedSchema(schemaPath);
        if (indexed == nullptr)
        {
            return;
        }
        const auto keywordMask = EnabledKeywords(schema.as_object(), indexed->second);
        const JsonSchemaKeywords object(schema.as_object(), keywordMask);
        AddSchemaNode(schema, object, indexed->first, keywordMask);
        if (const auto* reference = object.if_contains("$ref"))
        {
            const auto target = ResolveReference(*reference, ChildPath(schemaPath, "$ref"));
            if (!target)
            {
                return;
            }
            ValidateSchemaDefinition(*target->schema, target->path, depth + 1);
            if (m_dialect == JsonSchemaDialect::Draft7)
            {
                return;
            }
        }
        if (m_dialect == JsonSchemaDialect::Draft2019_09)
        {
            if (const auto* anchor = object.if_contains("$recursiveAnchor");
                anchor != nullptr && !anchor->is_bool())
            {
                AddError(
                    ChildPath(schemaPath, "$recursiveAnchor"),
                    "$recursiveAnchor must be a boolean");
            }
            if (const auto* reference = object.if_contains("$recursiveRef"))
            {
                const auto target = ResolveReference(
                    *reference, ChildPath(schemaPath, "$recursiveRef"), "$recursiveRef");
                if (!target)
                {
                    return;
                }
                ValidateSchemaDefinition(*target->schema, target->path, depth + 1);
                if (m_references.HasRecursiveAnchor(target->path))
                {
                    m_hasRecursiveRebinding = true;
                    while (!m_uncheckedRecursiveRoots.empty())
                    {
                        const auto* resource = m_uncheckedRecursiveRoots.back();
                        m_uncheckedRecursiveRoots.pop_back();
                        CheckRecursiveRoot(*resource, depth + 1);
                    }
                }
            }
        }
        else if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            if (const auto* reference = object.if_contains("$dynamicRef"))
            {
                const auto target = ResolveReference(
                    *reference, ChildPath(schemaPath, "$dynamicRef"), "$dynamicRef");
                if (!target)
                {
                    return;
                }
                ValidateSchemaDefinition(*target->schema, target->path, depth + 1);
            }
        }
        ValidateVocabulary(object, schemaPath);

        // Keep the recursive frame small by checking keyword groups in separate functions.
        ValidateValueDefinitions(object, schemaPath);
        ValidatePropertyDefinitions(object, schemaPath, depth);
        ValidateApplicatorDefinitions(object, schemaPath, depth);
        ValidateCompositionDefinitions(object, schemaPath, depth);
    }

    void ValidateValueDefinitions(const JsonSchemaKeywords& object, std::string_view schemaPath)
    {
        if (const auto* type = object.if_contains("type"))
        {
            bool valid = false;
            if (type->is_string())
            {
                valid = IsKnownType(ToStringView(type->as_string()));
            }
            else if (type->is_array() && !type->as_array().empty())
            {
                valid = std::all_of(
                            type->as_array().begin(), type->as_array().end(),
                            [](const JsonValue& candidate)
                            {
                                return candidate.is_string() &&
                                       IsKnownType(ToStringView(candidate.as_string()));
                            }) &&
                        !FindDuplicateIndex(type->as_array());
            }
            if (!valid)
            {
                AddError(
                    ChildPath(schemaPath, "type"),
                    "type must be a known type name or a non-empty array of type names");
            }
        }

        if (const auto* enumeration = object.if_contains("enum"))
        {
            const auto keywordPath = ChildPath(schemaPath, "enum");
            const bool strict = m_dialect == JsonSchemaDialect::Draft7;
            if (!enumeration->is_array() || (strict && enumeration->as_array().empty()))
            {
                AddError(
                    keywordPath, strict ? "enum must be a non-empty array of unique values"
                                        : "enum must be an array");
            }
            else if (
                CheckFiniteNumbers(
                    *enumeration,
                    [this, &keywordPath](std::string_view path)
                    {
                        AddError(keywordPath + std::string(path), "number must be finite");
                        return false;
                    }) &&
                strict && FindDuplicateIndex(enumeration->as_array()))
            {
                AddError(keywordPath, "enum must be a non-empty array of unique values");
            }
        }
        if (const auto* constant = object.if_contains("const"))
        {
            const auto keywordPath = ChildPath(schemaPath, "const");
            static_cast<void>(CheckFiniteNumbers(
                *constant,
                [this, &keywordPath](std::string_view path)
                {
                    AddError(keywordPath + std::string(path), "number must be finite");
                    return false;
                }));
        }

        constexpr Keyword sizeKeywords[] = {
            "minProperties", "maxProperties", "minItems", "maxItems", "minLength", "maxLength",
        };
        for (const Keyword keyword : sizeKeywords)
        {
            if (const auto* value = object.if_contains(keyword);
                value != nullptr && !IsNonNegativeInteger(*value))
            {
                AddError(
                    ChildPath(schemaPath, keyword.name),
                    std::string(keyword.name) + " must be a non-negative integer");
            }
        }
        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            constexpr Keyword containsSizeKeywords[] = {"minContains", "maxContains"};
            for (const Keyword keyword : containsSizeKeywords)
            {
                if (const auto* value = object.if_contains(keyword);
                    value != nullptr && !IsNonNegativeInteger(*value))
                {
                    AddError(
                        ChildPath(schemaPath, keyword.name),
                        std::string(keyword.name) + " must be a non-negative integer");
                }
            }
        }

        constexpr Keyword numberKeywords[] = {
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
        };
        for (const Keyword keyword : numberKeywords)
        {
            if (const auto* value = object.if_contains(keyword);
                value != nullptr &&
                (!IsNumber(*value) || (value->is_double() && !std::isfinite(value->as_double()))))
            {
                AddError(
                    ChildPath(schemaPath, keyword.name),
                    std::string(keyword.name) + " must be a finite number");
            }
        }
        if (const auto* value = object.if_contains("multipleOf"))
        {
            const auto keywordPath = ChildPath(schemaPath, "multipleOf");
            if (!IsNumber(*value) || (value->is_double() && !std::isfinite(value->as_double())) ||
                AsNumber(*value) <= 0)
            {
                AddError(keywordPath, "multipleOf must be a positive finite number");
            }
            else
            {
                const auto divisor = AsDecimal(*value);
                if (!divisor)
                {
                    AddError(keywordPath, divisor.error());
                }
                else
                {
                    m_divisors.push_back({value, divisor.value()});
                }
            }
        }

        if (const auto* pattern = object.if_contains("pattern"))
        {
            const auto patternPath = ChildPath(schemaPath, "pattern");
            if (!pattern->is_string())
            {
                AddError(patternPath, "pattern must be a string");
            }
            else
            {
                CheckPattern(*pattern, ToStringView(pattern->as_string()), patternPath);
            }
        }

        if (const auto* required = object.if_contains("required"))
        {
            const auto requiredPath = ChildPath(schemaPath, "required");
            if (!required->is_array())
            {
                AddError(requiredPath, "required must be an array of strings");
            }
            else
            {
                if (FindDuplicateIndex(required->as_array()))
                {
                    AddError(requiredPath, "required property names must be unique");
                }
                for (std::size_t index = 0; index < required->as_array().size(); ++index)
                {
                    if (!required->as_array()[index].is_string())
                    {
                        AddError(
                            ChildPath(requiredPath, std::to_string(index)),
                            "required property name must be a string");
                    }
                }
            }
        }

        if (const auto* unique = object.if_contains("uniqueItems");
            unique != nullptr && !unique->is_bool())
        {
            AddError(ChildPath(schemaPath, "uniqueItems"), "uniqueItems must be a boolean");
        }
    }

    void ValidatePropertyDefinitions(
        const JsonSchemaKeywords& object, std::string_view schemaPath, std::size_t depth)
    {
        if (const auto* properties = object.if_contains("properties"))
        {
            const auto propertiesPath = ChildPath(schemaPath, "properties");
            if (!properties->is_object())
            {
                AddError(propertiesPath, "properties must be an object");
            }
            else
            {
                for (const auto& property : properties->as_object())
                {
                    ValidateSchemaDefinition(
                        property.value(), ChildPath(propertiesPath, property.key()), depth + 1);
                }
            }
        }

        if (const auto* patterns = object.if_contains("patternProperties"))
        {
            const auto keywordPath = ChildPath(schemaPath, "patternProperties");
            if (!patterns->is_object())
            {
                AddError(keywordPath, "patternProperties must be an object");
            }
            else
            {
                for (const auto& pattern : patterns->as_object())
                {
                    const auto patternPath = ChildPath(keywordPath, pattern.key());
                    CheckPattern(pattern.value(), pattern.key(), patternPath);
                    ValidateSchemaDefinition(pattern.value(), patternPath, depth + 1);
                }
            }
        }
        if (const auto* names = object.if_contains("propertyNames"))
        {
            ValidateSchemaDefinition(*names, ChildPath(schemaPath, "propertyNames"), depth + 1);
        }

        const Keyword definitionsKeyword =
            m_dialect == JsonSchemaDialect::Draft7 ? Keyword("definitions") : Keyword("$defs");
        if (const auto* definitions = object.if_contains(definitionsKeyword))
        {
            const auto definitionsPath = ChildPath(schemaPath, definitionsKeyword.name);
            if (!definitions->is_object())
            {
                AddError(
                    definitionsPath, std::string(definitionsKeyword.name) + " must be an object");
            }
            else
            {
                for (const auto& definition : definitions->as_object())
                {
                    ValidateSchemaDefinition(
                        definition.value(), ChildPath(definitionsPath, definition.key()),
                        depth + 1);
                }
            }
        }

        ValidateDependenciesSchema(object, schemaPath, depth);
    }

    void ValidateApplicatorDefinitions(
        const JsonSchemaKeywords& object, std::string_view schemaPath, std::size_t depth)
    {
        if (const auto* contains = object.if_contains("contains"))
        {
            ValidateSchemaDefinition(*contains, ChildPath(schemaPath, "contains"), depth + 1);
        }
        constexpr Keyword conditionalKeywords[] = {"if", "then", "else"};
        for (const Keyword keyword : conditionalKeywords)
        {
            if (const auto* conditional = object.if_contains(keyword))
            {
                ValidateSchemaDefinition(
                    *conditional, ChildPath(schemaPath, keyword.name), depth + 1);
            }
        }

        if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            if (const auto* prefixItems = object.if_contains("prefixItems"))
            {
                const auto prefixPath = ChildPath(schemaPath, "prefixItems");
                if (!prefixItems->is_array() || prefixItems->as_array().empty())
                {
                    AddError(prefixPath, "prefixItems must be a non-empty array");
                }
                else
                {
                    for (std::size_t index = 0; index < prefixItems->as_array().size(); ++index)
                    {
                        ValidateSchemaDefinition(
                            prefixItems->as_array()[index],
                            ChildPath(prefixPath, std::to_string(index)), depth + 1);
                    }
                }
            }
        }

        if (const auto* additional = object.if_contains("additionalProperties"))
        {
            const auto additionalPath = ChildPath(schemaPath, "additionalProperties");
            if (!additional->is_bool() && !additional->is_object())
            {
                AddError(additionalPath, "additionalProperties must be a boolean or schema");
            }
            else
            {
                ValidateSchemaDefinition(*additional, additionalPath, depth + 1);
            }
        }
        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            constexpr Keyword unevaluatedKeywords[] = {
                "unevaluatedProperties",
                "unevaluatedItems",
            };
            for (const Keyword keyword : unevaluatedKeywords)
            {
                if (const auto* unevaluated = object.if_contains(keyword))
                {
                    m_evaluationRequirements.properties |= keyword.name == "unevaluatedProperties";
                    m_evaluationRequirements.items |= keyword.name == "unevaluatedItems";
                    ValidateSchemaDefinition(
                        *unevaluated, ChildPath(schemaPath, keyword.name), depth + 1);
                }
            }
        }

        if (const auto* items = object.if_contains("items"))
        {
            const auto itemsPath = ChildPath(schemaPath, "items");
            if (items->is_array() && m_dialect != JsonSchemaDialect::Draft2020_12)
            {
                if (items->as_array().empty())
                {
                    AddError(itemsPath, "tuple items must be a non-empty array of schemas");
                }
                for (std::size_t index = 0; index < items->as_array().size(); ++index)
                {
                    ValidateSchemaDefinition(
                        items->as_array()[index], ChildPath(itemsPath, std::to_string(index)),
                        depth + 1);
                }
            }
            else
            {
                ValidateSchemaDefinition(*items, itemsPath, depth + 1);
            }
        }
        if (m_dialect != JsonSchemaDialect::Draft2020_12)
        {
            if (const auto* additional = object.if_contains("additionalItems"))
            {
                ValidateSchemaDefinition(
                    *additional, ChildPath(schemaPath, "additionalItems"), depth + 1);
            }
        }
    }

    void ValidateCompositionDefinitions(
        const JsonSchemaKeywords& object, std::string_view schemaPath, std::size_t depth)
    {
        constexpr Keyword compositionKeywords[] = {"allOf", "anyOf", "oneOf"};
        for (const Keyword keyword : compositionKeywords)
        {
            if (const auto* alternatives = object.if_contains(keyword))
            {
                const auto keywordPath = ChildPath(schemaPath, keyword.name);
                if (!alternatives->is_array() || alternatives->as_array().empty())
                {
                    AddError(keywordPath, std::string(keyword.name) + " must be a non-empty array");
                }
                else
                {
                    for (std::size_t index = 0; index < alternatives->as_array().size(); ++index)
                    {
                        ValidateSchemaDefinition(
                            alternatives->as_array()[index],
                            ChildPath(keywordPath, std::to_string(index)), depth + 1);
                    }
                }
            }
        }
        if (const auto* negated = object.if_contains("not"))
        {
            ValidateSchemaDefinition(*negated, ChildPath(schemaPath, "not"), depth + 1);
        }
    }

    void ValidateDependenciesSchema(
        const JsonSchemaKeywords& schema, std::string_view schemaPath, std::size_t depth)
    {
        constexpr Keyword keywords[] = {
            "dependencies",
            "dependentRequired",
            "dependentSchemas",
        };
        for (const Keyword keyword : keywords)
        {
            if (keyword.name != "dependencies" && m_dialect == JsonSchemaDialect::Draft7)
            {
                continue;
            }
            const auto* dependencies = schema.if_contains(keyword);
            if (dependencies == nullptr)
            {
                continue;
            }
            const auto keywordPath = ChildPath(schemaPath, keyword.name);
            if (!dependencies->is_object())
            {
                AddError(keywordPath, std::string(keyword.name) + " must be an object");
                continue;
            }
            for (const auto& dependency : dependencies->as_object())
            {
                const auto dependencyPath = ChildPath(keywordPath, dependency.key());
                const auto& value = dependency.value();
                if (keyword.name == "dependentRequired" ||
                    (keyword.name == "dependencies" && value.is_array()))
                {
                    if (!value.is_array())
                    {
                        AddError(
                            dependencyPath, "dependentRequired value must be an array of strings");
                        continue;
                    }
                    if (FindDuplicateIndex(value.as_array()))
                    {
                        AddError(dependencyPath, "dependent property names must be unique");
                    }
                    for (std::size_t index = 0; index < value.as_array().size(); ++index)
                    {
                        if (!value.as_array()[index].is_string())
                        {
                            AddError(
                                ChildPath(dependencyPath, std::to_string(index)),
                                "dependent property name must be a string");
                        }
                    }
                }
                else
                {
                    ValidateSchemaDefinition(value, dependencyPath, depth + 1);
                }
            }
        }
    }

    JsonSchemaDialect m_dialect;
    std::size_t m_maxDepth;
    const std::vector<Ref<const JsonDocument>>& m_rootSchema;
    detail::JsonSchemaReferences& m_references;
    std::optional<JsonSchemaCompileError> m_compileError;
    std::unordered_set<const JsonValue*> m_checkedSchemas;
    std::vector<std::string> m_checkedResources;
    // Draft 2019-09 anchored resource roots entered before any rebinding recursive reference.
    std::vector<const std::string*> m_uncheckedRecursiveRoots;
    bool m_hasRecursiveRebinding = false;
    detail::JsonSchemaReferences::Patterns m_patterns;
    detail::JsonSchemaReferences::Divisors m_divisors;
    detail::JsonSchemaReferences::SchemaNodes m_schemaNodes;
    detail::JsonSchemaReferences::EvaluationRequirements m_evaluationRequirements;
}; // class JsonSchemaCompiler

// A lazily rendered JSON Pointer into the instance. Keys borrow from the instance or schema.
// A location must not outlive its parent; evaluation creates them along the call stack.
struct InstanceLocation
{
    const InstanceLocation* parent = nullptr;
    std::string_view key;
    std::size_t index = 0;
    bool isIndex = false;

    [[nodiscard]] InstanceLocation Property(std::string_view name) const noexcept
    {
        return {this, name, 0, false};
    }

    [[nodiscard]] InstanceLocation Item(std::size_t itemIndex) const noexcept
    {
        return {this, {}, itemIndex, true};
    }

    [[nodiscard]] std::string Path() const
    {
        std::string path;
        AppendTo(path);
        return path;
    }

    // Recursion is bounded by the evaluation depth that created the chain.
    void AppendTo(std::string& path) const
    {
        if (parent == nullptr)
        {
            return;
        }
        parent->AppendTo(path);
        if (isIndex)
        {
            detail::AppendPathToken(path, std::to_string(index));
        }
        else
        {
            detail::AppendPathToken(path, key);
        }
    }
}; // struct InstanceLocation

// The instance location and depth of one schema evaluation.
struct EvaluationFrame
{
    InstanceLocation instance;
    std::size_t depth = 0;

    // The same instance under a subschema or reference target.
    [[nodiscard]] EvaluationFrame Subschema() const noexcept { return {instance, depth + 1}; }

    [[nodiscard]] EvaluationFrame Property(std::string_view name) const noexcept
    {
        return {instance.Property(name), depth + 1};
    }

    [[nodiscard]] EvaluationFrame Item(std::size_t index) const noexcept
    {
        return {instance.Item(index), depth + 1};
    }
}; // struct EvaluationFrame

class JsonSchemaEvaluator
{
public:
    using RegexMatchContext = std::optional<detail::JsonSchemaRegex::MatchContext>;

    JsonSchemaEvaluator(
        JsonSchemaDialect dialect, const JsonSchemaValidationOptions& options,
        const std::vector<Ref<const JsonDocument>>& rootSchema,
        const detail::JsonSchemaReferences& references, RegexMatchContext& regexContext) :
        m_dialect(dialect),
        m_options(options),
        m_rootSchema(rootSchema),
        m_references(references),
        m_regexContext(regexContext),
        m_evaluationRequirements(references.Requirements())
    {
    }

    [[nodiscard]] JsonSchemaValidationResult ValidateInstance(
        const JsonValue& schema, const JsonValue& instance)
    {
        if (CheckFiniteNumbers(
                instance,
                [this](std::string_view path)
                {
                    AddError(std::string(path), SchemaLocation{"/0"}, "number must be finite");
                    return !ShouldStop();
                },
                [this](std::string_view path)
                {
                    AddEvaluationError(
                        JsonSchemaValidationStatus::ArrayItemsLimitExceeded,
                        {std::string(path), m_references.SchemaUri("/0"),
                         m_references.SchemaPath("/0"),
                         "instance array exceeds the maxArrayItems limit"});
                },
                [this](std::string_view path)
                {
                    AddEvaluationError(
                        JsonSchemaValidationStatus::ObjectPropertiesLimitExceeded,
                        {std::string(path), m_references.SchemaUri("/0"),
                         m_references.SchemaPath("/0"),
                         "instance object exceeds the maxObjectProperties limit"});
                },
                m_options.maxArrayItems, m_options.maxObjectProperties))
        {
            Validate(schema, instance, EvaluationFrame{});
        }
        return std::move(m_result);
    }

private:
    struct Evaluation
    {
        bool valid = true;
        std::vector<bool> properties;
        std::vector<bool> items;

        static void Mark(std::vector<bool>& locations, std::size_t index)
        {
            if (locations.size() <= index)
            {
                locations.resize(index + 1, false);
            }
            locations[index] = true;
        }

        void Merge(Evaluation&& other)
        {
            if (!other.valid)
            {
                return;
            }
            const auto merge = [](std::vector<bool>& target, std::vector<bool>& source)
            {
                if (source.empty())
                {
                    return;
                }
                if (target.empty())
                {
                    target = std::move(source);
                    return;
                }
                if (target.size() < source.size())
                {
                    target.resize(source.size(), false);
                }
                for (std::size_t index = 0; index < source.size(); ++index)
                {
                    target[index] = target[index] || source[index];
                }
            };
            merge(properties, other.properties);
            merge(items, other.items);
        }
    };

    struct ResourceScope
    {
        std::vector<const std::string*>& scope;
        bool pushed;

        ResourceScope(std::vector<const std::string*>& scope, const std::string* resource) :
            scope(scope),
            pushed(resource != nullptr && (scope.empty() || *scope.back() != *resource))
        {
            if (pushed)
            {
                scope.push_back(resource);
            }
        }

        ~ResourceScope()
        {
            if (pushed)
            {
                scope.pop_back();
            }
        }
    };

    class ActiveEvaluationScope
    {
    public:
        ActiveEvaluationScope(
            const ActiveEvaluationScope*& current, const JsonValue& schema,
            const JsonValue& instance, std::vector<std::string_view> resources,
            std::size_t maxErrors) :
            m_current(current),
            m_previous(current),
            m_schema(&schema),
            m_instance(&instance),
            m_resources(std::move(resources)),
            m_maxErrors(std::max<std::size_t>(maxErrors, 1))
        {
            m_current = this;
        }

        ActiveEvaluationScope(const ActiveEvaluationScope&) = delete;
        ActiveEvaluationScope& operator=(const ActiveEvaluationScope&) = delete;
        ActiveEvaluationScope(ActiveEvaluationScope&&) = delete;
        ActiveEvaluationScope& operator=(ActiveEvaluationScope&&) = delete;

        ~ActiveEvaluationScope() { m_current = m_previous; }

        [[nodiscard]] bool IsCycle() const
        {
            for (auto* active = m_previous; active != nullptr; active = active->m_previous)
            {
                if (active->m_schema == m_schema && active->m_instance == m_instance &&
                    active->m_resources == m_resources && active->m_maxErrors == m_maxErrors)
                {
                    return true;
                }
            }
            return false;
        }

    private:
        const ActiveEvaluationScope*& m_current;
        const ActiveEvaluationScope* m_previous;
        const JsonValue* m_schema;
        const JsonValue* m_instance;
        std::vector<std::string_view> m_resources;
        // A speculative branch may terminate earlier under its one-error policy.
        std::size_t m_maxErrors;
    }; // class ActiveEvaluationScope

    [[nodiscard]] std::vector<std::string_view> EvaluationResources() const
    {
        std::vector<std::string_view> resources;
        if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            // Only the first occurrence of an anchor-bearing resource can affect rebinding.
            for (const auto* resource : m_dynamicScope)
            {
                const auto* anchors = m_references.DynamicAnchors(*resource);
                if (anchors != nullptr && !anchors->empty() &&
                    std::find(resources.begin(), resources.end(), *resource) == resources.end())
                {
                    resources.push_back(*resource);
                }
            }
        }
        else if (m_dialect == JsonSchemaDialect::Draft2019_09)
        {
            // An unanchored resource cuts off the outer recursive scope.
            const std::string* recursiveResource = nullptr;
            for (auto scope = m_dynamicScope.rbegin(); scope != m_dynamicScope.rend(); ++scope)
            {
                if (!m_references.HasRecursiveAnchor(**scope))
                {
                    break;
                }
                recursiveResource = *scope;
            }
            if (recursiveResource != nullptr)
            {
                resources.push_back(*recursiveResource);
            }
        }
        return resources;
    }

    [[nodiscard]] bool HasEvaluationError() const noexcept
    {
        return m_result.status != JsonSchemaValidationStatus::Completed &&
               m_result.status != JsonSchemaValidationStatus::MaxErrorsReached;
    }

    [[nodiscard]] bool ShouldStop() const noexcept
    {
        return m_result.status != JsonSchemaValidationStatus::Completed;
    }

    // The reference was bound during compilation; only $dynamicRef consults the dynamic scope.
    [[nodiscard]] std::optional<ReferenceTarget> ResolveReference(
        const detail::JsonSchemaReferences::Resolution* resolution,
        const InstanceLocation& instance, const SchemaLocation& location)
    {
        const auto missing = [&]() -> std::optional<ReferenceTarget>
        {
            AddEvaluationError(
                JsonSchemaValidationStatus::InternalError, instance, location,
                "compiled " + std::string(location.keyword) + " target does not exist");
            return std::nullopt;
        };
        if (resolution == nullptr)
        {
            return missing();
        }
        if (!*resolution)
        {
            const auto& error = resolution->error();
            AddEvaluationError(
                JsonSchemaValidationStatus::InternalError,
                {instance.Path(), error.schemaUri, error.schemaPath, error.message});
            return std::nullopt;
        }
        const auto& resolved = resolution->value();
        if (location.keyword == "$dynamicRef" && !resolved.dynamicAnchor.empty())
        {
            for (const auto* resource : m_dynamicScope)
            {
                const auto* anchors = m_references.DynamicAnchors(*resource);
                if (anchors == nullptr)
                {
                    continue;
                }
                const auto anchor = anchors->find(resolved.dynamicAnchor);
                if (anchor != anchors->end())
                {
                    if (anchor->second == resolved.path)
                    {
                        break;
                    }
                    const auto* schema = detail::FindJsonSchemaValue(m_rootSchema, anchor->second);
                    return schema != nullptr ? ReferenceTarget{schema, anchor->second} : missing();
                }
            }
        }
        return resolved.schema != nullptr ? ReferenceTarget{resolved.schema, resolved.path}
                                          : missing();
    }

    void AddError(
        const InstanceLocation& instance, const SchemaLocation& schema, std::string_view message)
    {
        // Speculative branches and stopped evaluations never render the locations.
        AddError(
            m_collectErrors && !ShouldStop() ? instance.Path() : std::string(), schema, message);
    }

    void AddError(std::string instancePath, const SchemaLocation& schema, std::string_view message)
    {
        if (ShouldStop())
        {
            return;
        }
        ++m_errorCount;
        if (m_collectErrors)
        {
            const auto schemaPath = schema.Path();
            m_result.errors.push_back(
                {std::move(instancePath), m_references.SchemaUri(schemaPath),
                 m_references.SchemaPath(schemaPath), std::string(message)});
        }
        if (m_errorCount >= std::max<std::size_t>(m_options.maxErrors, 1))
        {
            m_result.status = JsonSchemaValidationStatus::MaxErrorsReached;
        }
    }

    void AddEvaluationError(JsonSchemaValidationStatus status, JsonSchemaValidationError error)
    {
        if (!ShouldStop())
        {
            m_result.errors.push_back(std::move(error));
            ++m_errorCount;
            m_result.status = status;
        }
    }

    void AddEvaluationError(
        JsonSchemaValidationStatus status, const InstanceLocation& instance,
        const SchemaLocation& schema, std::string message)
    {
        if (!ShouldStop())
        {
            const auto schemaPath = schema.Path();
            AddEvaluationError(
                status, {instance.Path(), m_references.SchemaUri(schemaPath),
                         m_references.SchemaPath(schemaPath), std::move(message)});
        }
    }

    void AddRegexError(
        const detail::JsonSchemaRegexError& error, const InstanceLocation& instance,
        const SchemaLocation& schema)
    {
        AddEvaluationError(error.status, instance, schema, error.message);
    }

    [[nodiscard]] const detail::JsonSchemaRegex* FindPattern(
        const JsonValue& owner, const InstanceLocation& instance, const SchemaLocation& schema)
    {
        const auto* expression = m_references.FindPattern(owner);
        if (expression == nullptr)
        {
            AddEvaluationError(
                JsonSchemaValidationStatus::InternalError, instance, schema,
                "compiled regular expression does not exist");
        }
        return expression;
    }

    [[nodiscard]] bool MatchesPattern(
        const detail::JsonSchemaRegex& expression, std::string_view value,
        const InstanceLocation& instance, const SchemaLocation& schema)
    {
        if (!m_regexContext)
        {
            m_regexContext.emplace(m_options.regex);
        }
        const auto result = expression.Matches(value, *m_regexContext);
        if (!result)
        {
            AddRegexError(result.error(), instance, schema);
            return false;
        }
        return result.value();
    }

    [[nodiscard]] std::optional<Evaluation> EvaluateBranch(
        const JsonValue& schema, const JsonValue& instance, const EvaluationFrame& frame)
    {
        if (ShouldStop())
        {
            return std::nullopt;
        }
        JsonSchemaValidationOptions options = m_options;
        options.maxErrors = 1;
        JsonSchemaEvaluator evaluator(
            m_dialect, options, m_rootSchema, m_references, m_regexContext);
        evaluator.m_collectErrors = false;
        evaluator.m_dynamicScope = m_dynamicScope;
        evaluator.m_activeEvaluation = m_activeEvaluation;
        auto evaluation = evaluator.Validate(schema, instance, frame);
        if (evaluator.HasEvaluationError())
        {
            AddEvaluationError(
                evaluator.m_result.status, std::move(evaluator.m_result.errors.back()));
            return std::nullopt;
        }
        return evaluation;
    }

    Evaluation Validate(
        const JsonValue& schema, const JsonValue& instance, const EvaluationFrame& frame)
    {
        Evaluation evaluation;
        const auto errorsBefore = m_errorCount;
        if (ShouldStop())
        {
            evaluation.valid = false;
            return evaluation;
        }
        const bool depthExceeded = frame.depth > m_options.maxEvaluationDepth;
        if (!depthExceeded && schema.is_bool() && schema.as_bool())
        {
            return evaluation;
        }
        // Compilation records every boolean and object schema that evaluation can reach.
        const auto* node = m_references.FindSchemaNode(schema);
        if (node == nullptr)
        {
            AddEvaluationError(
                JsonSchemaValidationStatus::InternalError,
                {frame.instance.Path(), {}, {}, "compiled schema does not exist"});
            evaluation.valid = false;
            return evaluation;
        }
        if (depthExceeded)
        {
            AddEvaluationError(
                JsonSchemaValidationStatus::DepthLimitExceeded, frame.instance,
                SchemaLocation{*node->path}, "maximum validation depth exceeded");
            evaluation.valid = false;
            return evaluation;
        }
        if (schema.is_bool())
        {
            AddError(
                frame.instance, SchemaLocation{*node->path},
                "value is rejected by the false schema");
            evaluation.valid = false;
            return evaluation;
        }

        std::optional<ResourceScope> resourceScope;
        std::optional<ActiveEvaluationScope> active;
        // Without references, evaluation can only descend into child schemas.
        if (m_references.HasReferences())
        {
            // In Draft 2020-12, only dynamic anchors can affect reference rebinding.
            if (m_dialect == JsonSchemaDialect::Draft2019_09 ||
                (m_dialect == JsonSchemaDialect::Draft2020_12 && m_references.HasDynamicAnchors()))
            {
                const auto* resource = m_references.Resource(*node->path);
                if (resource == nullptr)
                {
                    AddEvaluationError(
                        JsonSchemaValidationStatus::InternalError, frame.instance,
                        SchemaLocation{*node->path}, "compiled schema resource does not exist");
                    evaluation.valid = false;
                    return evaluation;
                }
                resourceScope.emplace(m_dynamicScope, resource);
            }
            const auto& activeScope = active.emplace(
                m_activeEvaluation, schema, instance, EvaluationResources(), m_options.maxErrors);
            if (activeScope.IsCycle())
            {
                AddEvaluationError(
                    JsonSchemaValidationStatus::EvaluationCycleDetected, frame.instance,
                    SchemaLocation{*node->path},
                    "schema evaluation cycle detected without instance progress");
                evaluation.valid = false;
                return evaluation;
            }
        }
        const JsonSchemaKeywords object(schema.as_object(), node->keywords, node->path);
        if (object.contains("$ref"))
        {
            const auto target =
                ResolveReference(node->reference, frame.instance, object.Location("$ref"));
            if (!target)
            {
                evaluation.valid = false;
                return evaluation;
            }
            auto referenced = Validate(*target->schema, instance, frame.Subschema());
            if (m_dialect == JsonSchemaDialect::Draft7)
            {
                return referenced;
            }
            evaluation.Merge(std::move(referenced));
        }
        if (ShouldStop())
        {
            evaluation.valid = false;
            return evaluation;
        }
        if (m_dialect == JsonSchemaDialect::Draft2019_09)
        {
            if (object.contains("$recursiveRef"))
            {
                auto target = ResolveReference(
                    node->dynamicReference, frame.instance, object.Location("$recursiveRef"));
                if (!target)
                {
                    evaluation.valid = false;
                    return evaluation;
                }
                if (m_references.HasRecursiveAnchor(target->path))
                {
                    // An unanchored resource ends the chain of recursive extensions.
                    for (auto scope = m_dynamicScope.rbegin(); scope != m_dynamicScope.rend();
                         ++scope)
                    {
                        if (!m_references.HasRecursiveAnchor(**scope))
                        {
                            break;
                        }
                        target->path = **scope;
                    }
                    target->schema = detail::FindJsonSchemaValue(m_rootSchema, target->path);
                    if (target->schema == nullptr)
                    {
                        AddEvaluationError(
                            JsonSchemaValidationStatus::InternalError, frame.instance,
                            object.Location("$recursiveRef"),
                            "compiled recursive resource does not exist");
                        evaluation.valid = false;
                        return evaluation;
                    }
                }
                evaluation.Merge(Validate(*target->schema, instance, frame.Subschema()));
            }
        }
        else if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            if (object.contains("$dynamicRef"))
            {
                const auto target = ResolveReference(
                    node->dynamicReference, frame.instance, object.Location("$dynamicRef"));
                if (!target)
                {
                    evaluation.valid = false;
                    return evaluation;
                }
                evaluation.Merge(Validate(*target->schema, instance, frame.Subschema()));
            }
        }
        ValidateType(object, node->types, instance, frame);
        ValidateEnumAndConst(object, instance, frame);
        ValidateCompositions(object, instance, frame, evaluation);

        if (instance.is_object())
        {
            ValidateObject(object, instance, frame, evaluation);
        }
        if (instance.is_array())
        {
            ValidateArray(object, instance.as_array(), frame, evaluation);
        }
        if (instance.is_string())
        {
            ValidateString(object, instance.as_string(), frame);
        }
        if (IsNumber(instance))
        {
            ValidateNumber(object, instance, frame);
        }
        evaluation.valid = m_errorCount == errorsBefore && !ShouldStop();
        return evaluation;
    }

    void ValidateType(
        const JsonSchemaKeywords& schema, JsonSchemaTypeMask allowedTypes,
        const JsonValue& instance, const EvaluationFrame& frame)
    {
        if (ShouldStop() || !schema.contains("type"))
        {
            return;
        }
        if ((allowedTypes & InstanceTypes(instance)) == 0)
        {
            AddError(
                frame.instance, schema.Location("type"), "value does not match the required type");
        }
    }

    void ValidateEnumAndConst(
        const JsonSchemaKeywords& schema, const JsonValue& instance, const EvaluationFrame& frame)
    {
        if (ShouldStop())
        {
            return;
        }
        if (const auto* enumValue = schema.if_contains("enum"))
        {
            if (!enumValue->is_array() ||
                (m_dialect == JsonSchemaDialect::Draft7 && enumValue->as_array().empty()))
            {
                AddError(
                    frame.instance, schema.Location("enum"),
                    m_dialect == JsonSchemaDialect::Draft7 ? "enum must be a non-empty array"
                                                           : "enum must be an array");
            }
            else if (
                std::none_of(
                    enumValue->as_array().begin(), enumValue->as_array().end(),
                    [&instance](const JsonValue& candidate)
                    { return JsonSchemaEqual(candidate, instance); }))
            {
                AddError(
                    frame.instance, schema.Location("enum"),
                    "value is not one of the allowed values");
            }
        }
        if (ShouldStop())
        {
            return;
        }
        if (const auto* constValue = schema.if_contains("const");
            constValue != nullptr && !JsonSchemaEqual(*constValue, instance))
        {
            AddError(
                frame.instance, schema.Location("const"),
                "value does not equal the required constant");
        }
    }

    void ValidateCompositions(
        const JsonSchemaKeywords& schema, const JsonValue& instance, const EvaluationFrame& frame,
        Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        if (const auto* allOf = schema.if_contains("allOf"))
        {
            const auto keywordPath = schema.Location("allOf");
            if (!allOf->is_array() || allOf->as_array().empty())
            {
                AddError(frame.instance, keywordPath, "allOf must be a non-empty array");
            }
            else
            {
                Evaluation combined;
                for (std::size_t index = 0; index < allOf->as_array().size(); ++index)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    auto branch = Validate(allOf->as_array()[index], instance, frame.Subschema());
                    combined.valid = combined.valid && branch.valid;
                    combined.Merge(std::move(branch));
                }
                evaluation.Merge(std::move(combined));
            }
        }

        ValidateAlternative(schema, "anyOf", instance, frame, false, evaluation);
        ValidateAlternative(schema, "oneOf", instance, frame, true, evaluation);

        if (ShouldStop())
        {
            return;
        }
        if (const auto* notSchema = schema.if_contains("not"))
        {
            const auto keywordPath = schema.Location("not");
            const auto matches = EvaluateBranch(*notSchema, instance, frame.Subschema());
            if (!matches)
            {
                return;
            }
            if (matches->valid)
            {
                AddError(frame.instance, keywordPath, "value matches the disallowed schema");
            }
        }

        if (ShouldStop())
        {
            return;
        }
        if (const auto* condition = schema.if_contains("if"))
        {
            auto matches = EvaluateBranch(*condition, instance, frame.Subschema());
            if (!matches)
            {
                return;
            }
            const Keyword keyword = matches->valid ? Keyword("then") : Keyword("else");
            evaluation.Merge(std::move(*matches));
            if (const auto* branch = schema.if_contains(keyword))
            {
                evaluation.Merge(Validate(*branch, instance, frame.Subschema()));
            }
        }
    }

    void ValidateAlternative(
        const JsonSchemaKeywords& schema, Keyword keyword, const JsonValue& instance,
        const EvaluationFrame& frame, bool exactlyOne, Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto* alternatives = schema.if_contains(keyword);
        if (alternatives == nullptr)
        {
            return;
        }

        const auto keywordPath = schema.Location(keyword);
        if (!alternatives->is_array() || alternatives->as_array().empty())
        {
            AddError(
                frame.instance, keywordPath,
                std::string(keyword.name) + " must be a non-empty array");
            return;
        }

        std::size_t matches = 0;
        Evaluation combined;
        for (std::size_t index = 0; index < alternatives->as_array().size(); ++index)
        {
            auto branchMatches =
                EvaluateBranch(alternatives->as_array()[index], instance, frame.Subschema());
            if (!branchMatches)
            {
                return;
            }
            if (branchMatches->valid)
            {
                ++matches;
                combined.Merge(std::move(*branchMatches));
            }
        }
        if ((!exactlyOne && matches == 0) || (exactlyOne && matches != 1))
        {
            AddError(
                frame.instance, keywordPath,
                exactlyOne ? "value must match exactly one schema"
                           : "value must match at least one schema");
        }
        else
        {
            evaluation.Merge(std::move(combined));
        }
    }

    void ValidateObject(
        const JsonSchemaKeywords& schema, const JsonValue& instanceValue,
        const EvaluationFrame& frame, Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto& instance = instanceValue.as_object();
        ValidateSizeKeyword(schema, "minProperties", instance.size(), true, frame);
        ValidateSizeKeyword(schema, "maxProperties", instance.size(), false, frame);

        if (ShouldStop())
        {
            return;
        }
        if (const auto* required = schema.if_contains("required"))
        {
            const auto keywordPath = schema.Location("required");
            if (!required->is_array())
            {
                AddError(frame.instance, keywordPath, "required must be an array of strings");
            }
            else
            {
                for (std::size_t index = 0; index < required->as_array().size(); ++index)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    const auto& name = required->as_array()[index];
                    if (!name.is_string())
                    {
                        AddError(
                            frame.instance, keywordPath.Index(index),
                            "required property name must be a string");
                    }
                    else if (!instance.contains(ToStringView(name.as_string())))
                    {
                        AddError(
                            frame.instance.Property(ToStringView(name.as_string())), keywordPath,
                            "required property is missing");
                    }
                }
            }
        }

        if (ShouldStop())
        {
            return;
        }
        const JsonObject* properties = nullptr;
        std::size_t matchedProperties = 0;
        if (const auto* propertiesValue = schema.if_contains("properties"))
        {
            const auto errorsBefore = m_errorCount;
            Evaluation propertiesEvaluation;
            if (!propertiesValue->is_object())
            {
                AddError(
                    frame.instance, schema.Location("properties"), "properties must be an object");
            }
            else
            {
                properties = &propertiesValue->as_object();
                for (const auto& property : *properties)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    const auto found = instance.find(property.key());
                    if (found != instance.end())
                    {
                        ++matchedProperties;
                        Validate(property.value(), found->value(), frame.Property(property.key()));
                        if (m_evaluationRequirements.properties)
                        {
                            Evaluation::Mark(
                                propertiesEvaluation.properties,
                                static_cast<std::size_t>(std::distance(instance.begin(), found)));
                        }
                    }
                }
            }
            propertiesEvaluation.valid = m_errorCount == errorsBefore;
            evaluation.Merge(std::move(propertiesEvaluation));
        }

        if (ShouldStop())
        {
            return;
        }
        // additionalProperties needs local coverage even when annotations are disabled.
        const auto* additional = matchedProperties == instance.size()
                                     ? nullptr
                                     : schema.if_contains("additionalProperties");
        std::vector<bool> patternMatches;
        if (const auto* patterns = schema.if_contains("patternProperties"))
        {
            const auto errorsBefore = m_errorCount;
            Evaluation patternsEvaluation;
            if (additional != nullptr)
            {
                patternMatches.resize(instance.size(), false);
            }
            const auto keywordPath = schema.Location("patternProperties");
            if (!patterns->is_object())
            {
                AddError(frame.instance, keywordPath, "patternProperties must be an object");
            }
            else
            {
                const auto validatePatterns = [&]<bool TrackMatches>()
                {
                    for (const auto& pattern : patterns->as_object())
                    {
                        if (ShouldStop())
                        {
                            return;
                        }
                        const auto patternPath = keywordPath.Key(pattern.key());
                        const auto* expression =
                            FindPattern(pattern.value(), frame.instance, patternPath);
                        if (!expression)
                        {
                            continue;
                        }
                        std::size_t index = 0;
                        for (const auto& property : instance)
                        {
                            if (ShouldStop())
                            {
                                return;
                            }
                            const auto name = property.key();
                            if (MatchesPattern(*expression, name, frame.instance, patternPath))
                            {
                                if constexpr (TrackMatches)
                                {
                                    patternMatches[index] = true;
                                }
                                Validate(pattern.value(), property.value(), frame.Property(name));
                                if (m_evaluationRequirements.properties)
                                {
                                    Evaluation::Mark(patternsEvaluation.properties, index);
                                }
                            }
                            ++index;
                        }
                    }
                };
                if (additional != nullptr)
                {
                    validatePatterns.operator()<true>();
                }
                else
                {
                    validatePatterns.operator()<false>();
                }
                if (ShouldStop())
                {
                    return;
                }
            }
            patternsEvaluation.valid = m_errorCount == errorsBefore;
            evaluation.Merge(std::move(patternsEvaluation));
        }

        if (ShouldStop())
        {
            return;
        }
        if (const auto* names = schema.if_contains("propertyNames"))
        {
            for (const auto& property : instance)
            {
                if (ShouldStop())
                {
                    return;
                }
                Validate(*names, JsonValue(property.key()), frame.Property(property.key()));
            }
        }

        if (ShouldStop())
        {
            return;
        }
        if (additional != nullptr)
        {
            const auto errorsBefore = m_errorCount;
            Evaluation additionalEvaluation;
            const auto keywordPath = schema.Location("additionalProperties");
            if (!additional->is_bool() && !additional->is_object())
            {
                AddError(
                    frame.instance, keywordPath,
                    "additionalProperties must be a boolean or schema");
                return;
            }
            std::size_t index = 0;
            for (const auto& property : instance)
            {
                if (ShouldStop())
                {
                    return;
                }
                const bool matched = !patternMatches.empty() && patternMatches[index];
                ++index;
                if (matched || (properties != nullptr && properties->contains(property.key())))
                {
                    continue;
                }
                if (m_evaluationRequirements.properties)
                {
                    Evaluation::Mark(additionalEvaluation.properties, index - 1);
                }
                Validate(*additional, property.value(), frame.Property(property.key()));
            }
            additionalEvaluation.valid = m_errorCount == errorsBefore;
            evaluation.Merge(std::move(additionalEvaluation));
        }

        ValidateDependencies(schema, instanceValue, frame, evaluation);
        if (ShouldStop())
        {
            return;
        }
        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            if (const auto* unevaluated = schema.if_contains("unevaluatedProperties"))
            {
                const auto errorsBefore = m_errorCount;
                Evaluation unevaluatedEvaluation;
                std::size_t index = 0;
                for (const auto& property : instance)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    if (index >= evaluation.properties.size() || !evaluation.properties[index])
                    {
                        Validate(*unevaluated, property.value(), frame.Property(property.key()));
                        Evaluation::Mark(unevaluatedEvaluation.properties, index);
                    }
                    ++index;
                }
                unevaluatedEvaluation.valid = m_errorCount == errorsBefore;
                evaluation.Merge(std::move(unevaluatedEvaluation));
            }
        }
    }

    void ValidateDependencies(
        const JsonSchemaKeywords& schema, const JsonValue& instanceValue,
        const EvaluationFrame& frame, Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto& instance = instanceValue.as_object();
        constexpr Keyword keywords[] = {
            "dependencies",
            "dependentRequired",
            "dependentSchemas",
        };
        for (const Keyword keyword : keywords)
        {
            if (ShouldStop())
            {
                return;
            }
            if (keyword.name != "dependencies" && m_dialect == JsonSchemaDialect::Draft7)
            {
                continue;
            }
            const auto* dependencies = schema.if_contains(keyword);
            if (dependencies == nullptr)
            {
                continue;
            }
            const auto keywordPath = schema.Location(keyword);
            for (const auto& dependency : dependencies->as_object())
            {
                if (ShouldStop())
                {
                    return;
                }
                if (!instance.contains(dependency.key()))
                {
                    continue;
                }
                const auto dependencyPath = keywordPath.Key(dependency.key());
                if (keyword.name == "dependentRequired" ||
                    (keyword.name == "dependencies" && dependency.value().is_array()))
                {
                    for (const auto& required : dependency.value().as_array())
                    {
                        if (ShouldStop())
                        {
                            return;
                        }
                        const auto requiredName = ToStringView(required.as_string());
                        if (!instance.contains(requiredName))
                        {
                            AddError(
                                frame.instance.Property(requiredName), dependencyPath,
                                "dependent property is missing");
                        }
                    }
                }
                else
                {
                    evaluation.Merge(
                        Validate(dependency.value(), instanceValue, frame.Subschema()));
                }
            }
        }
    }

    [[nodiscard]] std::size_t ValidateTupleItems(
        const JsonArray& schemas, const JsonArray& instance, const EvaluationFrame& frame,
        Evaluation& evaluation)
    {
        const auto errorsBefore = m_errorCount;
        Evaluation tupleEvaluation;
        const auto count = std::min(instance.size(), schemas.size());
        for (std::size_t index = 0; index < count; ++index)
        {
            if (ShouldStop())
            {
                break;
            }
            Validate(schemas[index], instance[index], frame.Item(index));
            if (m_evaluationRequirements.items)
            {
                Evaluation::Mark(tupleEvaluation.items, index);
            }
        }
        tupleEvaluation.valid = m_errorCount == errorsBefore;
        evaluation.Merge(std::move(tupleEvaluation));
        return count;
    }

    void ValidateArray(
        const JsonSchemaKeywords& schema, const JsonArray& instance, const EvaluationFrame& frame,
        Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        ValidateSizeKeyword(schema, "minItems", instance.size(), true, frame);
        ValidateSizeKeyword(schema, "maxItems", instance.size(), false, frame);

        if (ShouldStop())
        {
            return;
        }
        std::size_t itemStart = 0;
        if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            if (const auto* prefixItems = schema.if_contains("prefixItems");
                prefixItems != nullptr && prefixItems->is_array())
            {
                itemStart =
                    ValidateTupleItems(prefixItems->as_array(), instance, frame, evaluation);
            }
        }

        if (ShouldStop())
        {
            return;
        }
        if (const auto* unique = schema.if_contains("uniqueItems"))
        {
            const auto keywordPath = schema.Location("uniqueItems");
            if (!unique->is_bool())
            {
                AddError(frame.instance, keywordPath, "uniqueItems must be a boolean");
            }
            else if (unique->as_bool())
            {
                if (const auto duplicate = FindDuplicateIndex(instance))
                {
                    AddError(
                        frame.instance.Item(*duplicate), keywordPath, "array items must be unique");
                }
            }
        }

        if (ShouldStop())
        {
            return;
        }
        if (const auto* items = schema.if_contains("items"))
        {
            if (items->is_array())
            {
                itemStart = ValidateTupleItems(items->as_array(), instance, frame, evaluation);
                if (ShouldStop())
                {
                    return;
                }
                if (const auto* additional = schema.if_contains("additionalItems"))
                {
                    const auto errorsBefore = m_errorCount;
                    Evaluation additionalEvaluation;
                    for (std::size_t index = itemStart; index < instance.size(); ++index)
                    {
                        if (ShouldStop())
                        {
                            return;
                        }
                        Validate(*additional, instance[index], frame.Item(index));
                        if (m_evaluationRequirements.items)
                        {
                            Evaluation::Mark(additionalEvaluation.items, index);
                        }
                    }
                    additionalEvaluation.valid = m_errorCount == errorsBefore;
                    evaluation.Merge(std::move(additionalEvaluation));
                }
            }
            else
            {
                const auto errorsBefore = m_errorCount;
                Evaluation itemsEvaluation;
                for (std::size_t index = itemStart; index < instance.size(); ++index)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    Validate(*items, instance[index], frame.Item(index));
                    if (m_evaluationRequirements.items)
                    {
                        Evaluation::Mark(itemsEvaluation.items, index);
                    }
                }
                itemsEvaluation.valid = m_errorCount == errorsBefore;
                evaluation.Merge(std::move(itemsEvaluation));
            }
        }

        ValidateContains(schema, instance, frame, evaluation);
        if (ShouldStop())
        {
            return;
        }
        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            if (const auto* unevaluated = schema.if_contains("unevaluatedItems"))
            {
                const auto errorsBefore = m_errorCount;
                Evaluation unevaluatedEvaluation;
                for (std::size_t index = 0; index < instance.size(); ++index)
                {
                    if (ShouldStop())
                    {
                        return;
                    }
                    if (index >= evaluation.items.size() || !evaluation.items[index])
                    {
                        Validate(*unevaluated, instance[index], frame.Item(index));
                        Evaluation::Mark(unevaluatedEvaluation.items, index);
                    }
                }
                unevaluatedEvaluation.valid = m_errorCount == errorsBefore;
                evaluation.Merge(std::move(unevaluatedEvaluation));
            }
        }
    }

    void ValidateContains(
        const JsonSchemaKeywords& schema, const JsonArray& instance, const EvaluationFrame& frame,
        Evaluation& evaluation)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto* contains = schema.if_contains("contains");
        if (contains == nullptr)
        {
            return;
        }

        std::size_t matches = 0;
        Evaluation containsEvaluation;
        const auto keywordPath = schema.Location("contains");
        for (std::size_t index = 0; index < instance.size(); ++index)
        {
            const auto itemMatches = EvaluateBranch(*contains, instance[index], frame.Item(index));
            if (!itemMatches)
            {
                return;
            }
            if (itemMatches->valid)
            {
                ++matches;
                if (m_evaluationRequirements.items)
                {
                    Evaluation::Mark(containsEvaluation.items, index);
                }
            }
        }

        const auto* minContains =
            m_dialect != JsonSchemaDialect::Draft7 ? schema.if_contains("minContains") : nullptr;
        const auto* maxContains =
            m_dialect != JsonSchemaDialect::Draft7 ? schema.if_contains("maxContains") : nullptr;
        const JsonValue count(matches);
        if (minContains != nullptr ? CompareNumbers(count, *minContains) < 0 : matches == 0)
        {
            AddError(
                frame.instance,
                minContains != nullptr ? schema.Location("minContains") : keywordPath,
                "array contains fewer matching items than required");
        }
        else if (maxContains != nullptr && CompareNumbers(count, *maxContains) > 0)
        {
            AddError(
                frame.instance, schema.Location("maxContains"),
                "array contains more matching items than allowed");
        }
        else if (m_dialect == JsonSchemaDialect::Draft2020_12)
        {
            evaluation.Merge(std::move(containsEvaluation));
        }
    }

    void ValidateString(
        const JsonSchemaKeywords& schema, const JsonString& instance, const EvaluationFrame& frame)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto value = ToStringView(instance);
        if (schema.contains("minLength") || schema.contains("maxLength"))
        {
            const auto length = Utf8CodePointCount(value);
            ValidateSizeKeyword(schema, "minLength", length, true, frame);
            ValidateSizeKeyword(schema, "maxLength", length, false, frame);
        }

        if (ShouldStop())
        {
            return;
        }
        if (const auto* pattern = schema.if_contains("pattern"))
        {
            const auto keywordPath = schema.Location("pattern");
            if (!pattern->is_string())
            {
                AddError(frame.instance, keywordPath, "pattern must be a string");
                return;
            }
            const auto* expression = FindPattern(*pattern, frame.instance, keywordPath);
            if (expression)
            {
                if (!MatchesPattern(*expression, value, frame.instance, keywordPath))
                {
                    AddError(
                        frame.instance, keywordPath, "string does not match the required pattern");
                }
            }
        }
    }

    void ValidateNumber(
        const JsonSchemaKeywords& schema, const JsonValue& instance, const EvaluationFrame& frame)
    {
        if (ShouldStop())
        {
            return;
        }
        if (instance.is_double() && !std::isfinite(instance.as_double()))
        {
            AddError(frame.instance, schema.Location(), "number must be finite");
            return;
        }

        ValidateNumberLimit(schema, "minimum", instance, frame, false, false);
        ValidateNumberLimit(schema, "maximum", instance, frame, true, false);
        ValidateNumberLimit(schema, "exclusiveMinimum", instance, frame, false, true);
        ValidateNumberLimit(schema, "exclusiveMaximum", instance, frame, true, true);

        if (ShouldStop())
        {
            return;
        }
        if (const auto* multipleOf = schema.if_contains("multipleOf"))
        {
            bool isMultiple = false;
            if (!instance.is_double() && !multipleOf->is_double())
            {
                isMultiple = IntegerMagnitude(instance) % IntegerMagnitude(*multipleOf) == 0;
            }
            else
            {
                const auto value = AsDecimal(instance);
                if (!value)
                {
                    AddError(frame.instance, schema.Location("multipleOf"), value.error());
                    return;
                }
                const auto* divisor = m_references.FindDivisor(*multipleOf);
                if (divisor == nullptr)
                {
                    AddEvaluationError(
                        JsonSchemaValidationStatus::InternalError, frame.instance,
                        schema.Location("multipleOf"),
                        "compiled multipleOf divisor does not exist");
                    return;
                }
                isMultiple = IsDecimalMultiple(value.value(), *divisor);
            }
            if (!isMultiple)
            {
                AddError(
                    frame.instance, schema.Location("multipleOf"),
                    "number is not a multiple of the required value");
            }
        }
    }

    void ValidateSizeKeyword(
        const JsonSchemaKeywords& schema, Keyword keyword, std::size_t actual, bool minimum,
        const EvaluationFrame& frame)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto* constraint = schema.if_contains(keyword);
        if (constraint == nullptr)
        {
            return;
        }
        if (!IsNonNegativeInteger(*constraint))
        {
            AddError(
                frame.instance, schema.Location(keyword),
                std::string(keyword.name) + " must be a non-negative integer");
            return;
        }
        const auto comparison = CompareNumbers(JsonValue(actual), *constraint);
        if ((minimum && comparison < 0) || (!minimum && comparison > 0))
        {
            AddError(
                frame.instance, schema.Location(keyword),
                minimum ? "value has fewer elements than allowed"
                        : "value has more elements than allowed");
        }
    }

    void ValidateNumberLimit(
        const JsonSchemaKeywords& schema, Keyword keyword, const JsonValue& instance,
        const EvaluationFrame& frame, bool maximum, bool exclusive)
    {
        if (ShouldStop())
        {
            return;
        }
        const auto* limit = schema.if_contains(keyword);
        if (limit == nullptr)
        {
            return;
        }
        if (!IsNumber(*limit))
        {
            AddError(
                frame.instance, schema.Location(keyword),
                std::string(keyword.name) + " must be a number");
            return;
        }
        const auto comparison = CompareNumbers(instance, *limit);
        if (comparison == std::partial_ordering::unordered)
        {
            AddError(frame.instance, schema.Location(keyword), "numbers cannot be compared");
            return;
        }
        const bool fails = maximum ? (exclusive ? comparison >= 0 : comparison > 0)
                                   : (exclusive ? comparison <= 0 : comparison < 0);
        if (fails)
        {
            AddError(
                frame.instance, schema.Location(keyword),
                maximum ? "number is greater than the allowed maximum"
                        : "number is less than the allowed minimum");
        }
    }

    JsonSchemaDialect m_dialect;
    JsonSchemaValidationOptions m_options;
    const std::vector<Ref<const JsonDocument>>& m_rootSchema;
    const detail::JsonSchemaReferences& m_references;
    RegexMatchContext& m_regexContext;
    JsonSchemaValidationResult m_result;
    std::size_t m_errorCount = 0;
    bool m_collectErrors = true;
    detail::JsonSchemaReferences::EvaluationRequirements m_evaluationRequirements;
    std::vector<const std::string*> m_dynamicScope;
    const ActiveEvaluationScope* m_activeEvaluation = nullptr;
}; // class JsonSchemaEvaluator

[[nodiscard]] Result<detail::JsonSchemaReferences, JsonSchemaCompileError> CompileReferences(
    const Ref<const JsonDocument>& document, JsonSchemaDialect dialect,
    const JsonSchemaCompileOptions& compileOptions)
{
    const auto maxCompileDepth = compileOptions.maxCompilationDepth;
    auto references =
        detail::JsonSchemaReferences::Compile(document, dialect, maxCompileDepth, compileOptions);
    if (!references)
    {
        return Failure(std::move(references.error()));
    }
    const auto& documents = references.value().Documents();
    JsonSchemaCompiler compiler(references.value(), maxCompileDepth);
    auto patterns = compiler.CheckSchema(documents[0]->Root());
    if (!patterns)
    {
        return Failure(std::move(patterns.error()));
    }
    references.value().SetPatterns(std::move(patterns.value()));
    references.value().SetDivisors(compiler.TakeDivisors());
    references.value().SetEvaluationRequirements(compiler.Requirements());
    references.value().SetSchemaNodes(compiler.TakeSchemaNodes());
    return references;
}

} // namespace

JsonSchema::JsonSchema(
    JsonSchemaDialect dialect, std::shared_ptr<const detail::JsonSchemaReferences> references) :
    m_dialect(dialect),
    m_references(std::move(references))
{
}

Result<JsonSchema, JsonSchemaCompileError> JsonSchema::Compile(
    Ref<const JsonDocument> document, const JsonSchemaCompileOptions& compileOptions)
{
    if (!document)
    {
        return Failure(
            JsonSchemaCompileError{
                JsonSchemaCompileErrorCode::InvalidSchema, {}, {}, "root schema document is null"});
    }
    const auto dialect = compileOptions.dialect;
    if (dialect != JsonSchemaDialect::Draft7 && dialect != JsonSchemaDialect::Draft2019_09 &&
        dialect != JsonSchemaDialect::Draft2020_12)
    {
        return Failure(
            JsonSchemaCompileError{
                JsonSchemaCompileErrorCode::InvalidDialect,
                document->Uri(),
                {},
                "dialect option is not a valid JsonSchemaDialect value",
            });
    }

    auto references = CompileReferences(document, dialect, compileOptions);
    if (!references)
    {
        return Failure(std::move(references.error()));
    }
    const auto resolvedDialect = references.value().Dialect();
    return Success(JsonSchema(
        resolvedDialect,
        std::make_shared<const detail::JsonSchemaReferences>(std::move(references.value()))));
}

JsonSchemaDialect JsonSchema::Dialect() const noexcept
{
    return m_dialect;
}

JsonSchemaValidationResult JsonSchema::Validate(
    const JsonValue& instance, const JsonSchemaValidationOptions& options) const
{
    const auto& documents = m_references->Documents();
    JsonSchemaEvaluator::RegexMatchContext regexContext;
    JsonSchemaEvaluator evaluator(m_dialect, options, documents, *m_references, regexContext);
    return evaluator.ValidateInstance(documents[0]->Root(), instance);
}

} // namespace rad
