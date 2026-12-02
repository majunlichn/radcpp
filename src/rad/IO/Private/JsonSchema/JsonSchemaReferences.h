#pragma once

#include <rad/IO/JsonSchema.h>

#include "JsonSchemaDialects.h"
#include "JsonSchemaKeywords.h"
#include "JsonSchemaRegex.h"
#include "JsonSchemaPaths.h"
#include "JsonSchemaValues.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

namespace rad::detail
{

struct JsonSchemaStringHash
{
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view value) const noexcept
    {
        return std::hash<std::string_view>{}(value);
    }
};

template <typename Value>
using JsonSchemaStringMap =
    std::unordered_map<std::string, Value, JsonSchemaStringHash, std::equal_to<>>;

class JsonSchemaReferences
{
public:
    JsonSchemaReferences() = default;
    JsonSchemaReferences(const JsonSchemaReferences&) = delete;
    JsonSchemaReferences& operator=(const JsonSchemaReferences&) = delete;
    JsonSchemaReferences(JsonSchemaReferences&&) = default;
    JsonSchemaReferences& operator=(JsonSchemaReferences&&) = default;

    struct Target
    {
        std::string path;
        std::string dynamicAnchor;
        // Points into a retained document after reference discovery finishes.
        const JsonValue* schema = nullptr;
    };

    using Resolution = Result<Target, JsonSchemaCompileError>;
    using Anchors = std::unordered_map<std::string, std::string>;
    // Keyed by a pattern keyword's value or by a patternProperties member's subschema.
    using Patterns = boost::unordered_flat_map<const JsonValue*, JsonSchemaRegex>;

    struct Divisor
    {
        const JsonValue* value;
        JsonSchemaDecimalNumber number;
    };

    using Divisors = std::vector<Divisor>;
    // A reference index entry; its key is the schema location's stable internal path.
    using IndexedSchema = JsonSchemaStringMap<JsonSchemaVocabularyProfile>::value_type;

    // A checked schema: its indexed path, the keywords its vocabulary profile enables, and
    // values prepared for them.
    struct SchemaNode
    {
        const std::string* path = nullptr;
        JsonSchemaKeywordMask keywords = 0;
        // Bound $ref, and bound $recursiveRef or $dynamicRef; null when absent or unindexed.
        const Resolution* reference = nullptr;
        const Resolution* dynamicReference = nullptr;
        // One bit per type name that the type keyword allows.
        std::uint8_t types = 0;
    };

    // Keyed by boolean and object schemas in the retained documents.
    using SchemaNodes = boost::unordered_flat_map<const JsonValue*, SchemaNode>;

    // Conservative across checked schemas, including reference and dynamic-anchor targets.
    struct EvaluationRequirements
    {
        bool properties = false;
        bool items = false;
    };

    [[nodiscard]] static Result<JsonSchemaReferences, JsonSchemaCompileError> Compile(
        const Ref<const JsonDocument>& document, JsonSchemaDialect dialect, std::size_t maxDepth,
        const JsonSchemaCompileOptions& options);

    [[nodiscard]] bool HasReferences() const noexcept { return !m_targets.empty(); }
    [[nodiscard]] bool HasDynamicAnchors() const noexcept { return !m_dynamicAnchors.empty(); }
    [[nodiscard]] const Resolution* Find(std::string_view referencePath) const;
    [[nodiscard]] const std::vector<Ref<const JsonDocument>>& Documents() const;
    [[nodiscard]] std::string SchemaPath(std::string_view path) const;
    [[nodiscard]] std::string SchemaUri(std::string_view path) const;
    [[nodiscard]] const std::string* Resource(std::string_view schemaPath) const;
    [[nodiscard]] bool HasRecursiveAnchor(std::string_view resourcePath) const;
    [[nodiscard]] const Anchors* DynamicAnchors(std::string_view resourcePath) const;
    [[nodiscard]] JsonSchemaDialect Dialect() const;
    [[nodiscard]] const JsonSchemaVocabularyProfile* Profile(std::string_view schemaPath) const;
    [[nodiscard]] const IndexedSchema* FindIndexedSchema(std::string_view schemaPath) const;
    void SetSchemaNodes(SchemaNodes nodes);
    // Null for schemas that compilation did not check.
    [[nodiscard]] const SchemaNode* FindSchemaNode(const JsonValue& schema) const;
    [[nodiscard]] const JsonSchemaCompileError* ProfileError(std::string_view schemaPath) const;
    void SetPatterns(Patterns patterns);
    [[nodiscard]] const JsonSchemaRegex* FindPattern(const JsonValue& owner) const;
    void SetDivisors(Divisors divisors);
    [[nodiscard]] const JsonSchemaDecimalNumber* FindDivisor(const JsonValue& value) const;
    void SetEvaluationRequirements(EvaluationRequirements requirements);
    [[nodiscard]] EvaluationRequirements Requirements() const noexcept;

private:
    JsonSchemaStringMap<Resolution> m_targets;
    // Internal paths begin with a document index; public diagnostics omit that prefix.
    std::vector<Ref<const JsonDocument>> m_documents;
    std::vector<std::string> m_uris;
    JsonSchemaStringMap<std::string> m_schemaResources;
    JsonSchemaStringMap<Anchors> m_dynamicAnchors;
    JsonSchemaDialect m_dialect = JsonSchemaDialect::Draft2020_12;
    JsonSchemaStringMap<JsonSchemaVocabularyProfile> m_profiles;
    // Node paths refer to stable keys in m_profiles.
    SchemaNodes m_schemaNodes;
    JsonSchemaStringMap<JsonSchemaCompileError> m_profileErrors;
    Patterns m_patterns;
    // Sorted by the addresses of multipleOf values in the retained documents.
    Divisors m_divisors;
    EvaluationRequirements m_evaluationRequirements;
}; // class JsonSchemaReferences

} // namespace rad::detail
