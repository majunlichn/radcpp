#include <rad/IO/JsonSchema.h>

#include "JsonSchema.test.h"

#include <gtest/gtest.h>

#include <string_view>
#include <cstddef>
#include <utility>
#include <cstdint>
#include <limits>
#include <cmath>
#include <string>
#include <charconv>
#include <system_error>

using rad::test::FormatValidationErrors;
using rad::test::MakeJsonDocument;

TEST(JsonSchema, DocumentationExamples)
{
    // From https://json-schema.org/learn/miscellaneous-examples.
    // The arrays example is omitted because it requires unsupported $ref resolution.
    struct Example
    {
        std::string_view name;
        std::string_view schema;
        std::string_view data;
        bool valid;
    };

    constexpr Example examples[] = {
        {
            "basic person",
            R"json({
  "$id": "https://example.com/person.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Person",
  "type": "object",
  "properties": {
    "firstName": {
      "type": "string",
      "description": "The person's first name."
    },
    "lastName": {
      "type": "string",
      "description": "The person's last name."
    },
    "age": {
      "description": "Age in years which must be equal to or greater than zero.",
      "type": "integer",
      "minimum": 0
    }
  }
})json",
            R"json({"firstName": "John", "lastName": "Doe", "age": 21})json",
            true,
        },
        {
            "enumerated values",
            R"json({
  "$id": "https://example.com/enumerated-values.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Enumerated Values",
  "type": "object",
  "properties": {
    "data": {"enum": [42, true, "hello", null, [1, 2, 3]]}
  }
})json",
            R"json({"data": [1, 2, 3]})json",
            true,
        },
        {
            "regular expression",
            R"json({
  "$id": "https://example.com/regex-pattern.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Regular Expression Pattern",
  "type": "object",
  "properties": {
    "code": {"type": "string", "pattern": "^[A-Z]{3}-\\d{3}$"}
  }
})json",
            R"json({"code": "ABC-123"})json",
            true,
        },
        {
            "complex nested object",
            R"json({
  "$id": "https://example.com/complex-object.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Complex Object",
  "type": "object",
  "required": ["name", "age"],
  "properties": {
    "name": {"type": "string"},
    "age": {"type": "integer", "minimum": 0},
    "address": {
      "type": "object",
      "required": ["street", "city", "state", "postalCode"],
      "properties": {
        "street": {"type": "string"},
        "city": {"type": "string"},
        "state": {"type": "string"},
        "postalCode": {"type": "string", "pattern": "\\d{5}"}
      }
    },
    "hobbies": {"type": "array", "items": {"type": "string"}}
  }
})json",
            R"json({
  "name": "John Doe",
  "age": 25,
  "address": {
    "street": "123 Main St",
    "city": "New York",
    "state": "NY",
    "postalCode": "10001"
  },
  "hobbies": ["reading", "running"]
})json",
            true,
        },
        {
            "conditional dependent required",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentRequired.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentRequired",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "bar": {"type": "string"}
  },
  "dependentRequired": {"foo": ["bar"]}
})json",
            R"json({"foo": true, "bar": "Hello World"})json",
            true,
        },
        {
            "conditional dependent required without either property",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentRequired.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentRequired",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "bar": {"type": "string"}
  },
  "dependentRequired": {"foo": ["bar"]}
})json",
            R"json({})json",
            true,
        },
        {
            "conditional dependent required missing property",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentRequired.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentRequired",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "bar": {"type": "string"}
  },
  "dependentRequired": {"foo": ["bar"]}
})json",
            R"json({"foo": true})json",
            false,
        },
        {
            "conditional dependent schema",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentSchemas.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentSchemas",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "propertiesCount": {"type": "integer", "minimum": 0}
  },
  "dependentSchemas": {
    "foo": {
      "required": ["propertiesCount"],
      "properties": {"propertiesCount": {"minimum": 7}}
    }
  }
})json",
            R"json({"foo": true, "propertiesCount": 10})json",
            true,
        },
        {
            "conditional dependent schema without triggering property",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentSchemas.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentSchemas",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "propertiesCount": {"type": "integer", "minimum": 0}
  },
  "dependentSchemas": {
    "foo": {
      "required": ["propertiesCount"],
      "properties": {"propertiesCount": {"minimum": 7}}
    }
  }
})json",
            R"json({"propertiesCount": 5})json",
            true,
        },
        {
            "conditional dependent schema below conditional minimum",
            R"json({
  "$id": "https://example.com/conditional-validation-dependentSchemas.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with dependentSchemas",
  "type": "object",
  "properties": {
    "foo": {"type": "boolean"},
    "propertiesCount": {"type": "integer", "minimum": 0}
  },
  "dependentSchemas": {
    "foo": {
      "required": ["propertiesCount"],
      "properties": {"propertiesCount": {"minimum": 7}}
    }
  }
})json",
            R"json({"foo": true, "propertiesCount": 5})json",
            false,
        },
        {
            "conditional member",
            R"json({
  "$id": "https://example.com/conditional-validation-if-else.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with If-Else",
  "type": "object",
  "required": ["isMember"],
  "properties": {
    "isMember": {"type": "boolean"},
    "membershipNumber": {"type": "string"}
  },
  "if": {"properties": {"isMember": {"const": true}}},
  "then": {
    "properties": {
      "membershipNumber": {"type": "string", "minLength": 10, "maxLength": 10}
    }
  },
  "else": {
    "properties": {
      "membershipNumber": {"type": "string", "minLength": 15}
    }
  }
})json",
            R"json({"isMember": true, "membershipNumber": "1234567890"})json",
            true,
        },
        {
            "conditional guest",
            R"json({
  "$id": "https://example.com/conditional-validation-if-else.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Conditional Validation with If-Else",
  "type": "object",
  "required": ["isMember"],
  "properties": {
    "isMember": {"type": "boolean"},
    "membershipNumber": {"type": "string"}
  },
  "if": {"properties": {"isMember": {"const": true}}},
  "then": {
    "properties": {
      "membershipNumber": {"type": "string", "minLength": 10, "maxLength": 10}
    }
  },
  "else": {
    "properties": {
      "membershipNumber": {"type": "string", "minLength": 15}
    }
  }
})json",
            R"json({"isMember": false, "membershipNumber": "GUEST1234567890"})json",
            true,
        },
    };

    for (const auto& example : examples)
    {
        SCOPED_TRACE(example.name);
        const auto schema = rad::ParseJson(example.schema);
        ASSERT_TRUE(schema) << schema.error().message();
        const auto data = rad::ParseJson(example.data);
        ASSERT_TRUE(data) << data.error().message();

        const auto compiled = rad::JsonSchema::Compile(MakeJsonDocument(schema.value()));
        ASSERT_TRUE(compiled) << compiled.error().schemaPath << ": " << compiled.error().message;
        const auto result = compiled.value().Validate(data.value());
        EXPECT_EQ(static_cast<bool>(result), example.valid) << FormatValidationErrors(result);
    }
}

TEST(JsonSchema, CompilationDepth)
{
    EXPECT_EQ(rad::JsonSchemaCompileOptions{}.maxCompilationDepth, 128);
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/root.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        options.maxCompilationDepth = 0;
        EXPECT_TRUE(rad::JsonSchema::Compile(MakeJsonDocument(true, rootUri), options));
        EXPECT_TRUE(
            rad::JsonSchema::Compile(
                MakeJsonDocument(rad::JsonObject{{"type", "integer"}}, rootUri), options));
        const rad::JsonValue nested = rad::JsonObject{{"allOf", rad::JsonArray{true, true, true}}};
        const auto limited = rad::JsonSchema::Compile(MakeJsonDocument(nested, rootUri), options);
        ASSERT_FALSE(limited);
        EXPECT_EQ(limited.error().code, rad::JsonSchemaCompileErrorCode::DepthLimitExceeded);
        EXPECT_EQ(limited.error().schemaUri, rootUri);
        EXPECT_EQ(limited.error().schemaPath, "/allOf/0");
        options.maxCompilationDepth = 1;
        EXPECT_TRUE(rad::JsonSchema::Compile(MakeJsonDocument(nested, rootUri), options));

        options.documents = {
            MakeJsonDocument(rad::JsonObject{{"$ref", "b.json"}}, "https://example.com/a.json"),
            MakeJsonDocument(rad::JsonObject{{"$ref", "c.json"}}, "https://example.com/b.json"),
            MakeJsonDocument(rad::JsonObject{{"type", "integer"}}, "https://example.com/c.json"),
        };
        const rad::JsonValue referenced = rad::JsonObject{{"$ref", "a.json"}};
        options.maxCompilationDepth = 2;
        const auto referenceLimited =
            rad::JsonSchema::Compile(MakeJsonDocument(referenced, rootUri), options);
        ASSERT_FALSE(referenceLimited);
        EXPECT_EQ(
            referenceLimited.error().code, rad::JsonSchemaCompileErrorCode::DepthLimitExceeded);
        EXPECT_EQ(referenceLimited.error().schemaUri, "https://example.com/c.json");
        EXPECT_EQ(referenceLimited.error().schemaPath, "");
        options.maxCompilationDepth = 3;
        const auto compiled =
            rad::JsonSchema::Compile(MakeJsonDocument(referenced, rootUri), options);
        ASSERT_TRUE(compiled) << compiled.error().message;
        EXPECT_TRUE(compiled.value().Validate(1));
        rad::JsonSchemaValidationOptions validationOptions;
        validationOptions.maxEvaluationDepth = 2;
        const auto evaluationLimited = compiled.value().Validate(1, validationOptions);
        ASSERT_FALSE(evaluationLimited);
        ASSERT_EQ(evaluationLimited.errors.size(), 1);
        EXPECT_EQ(evaluationLimited.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
        validationOptions.maxEvaluationDepth = 3;
        EXPECT_TRUE(compiled.value().Validate(1, validationOptions));
    }
}

TEST(JsonSchema, CompilationSharedReferences)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const auto definitions =
            dialect == rad::JsonSchemaDialect::Draft7 ? "definitions" : "$defs";
        const auto reference = "#/" + std::string(definitions) + "/shared";
        rad::JsonObject properties;
        for (std::size_t index = 0; index < 512; ++index)
        {
            properties.emplace("p" + std::to_string(index), rad::JsonObject{{"$ref", reference}});
        }
        rad::JsonValue schema = rad::JsonObject{
            {definitions,
             rad::JsonObject{{"shared", rad::JsonObject{{"type", "integer"}, {"minimum", 0}}}}},
            {"properties", std::move(properties)},
        };
        const std::string rootUri = "https://example.com/shared.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto compiled = rad::JsonSchema::Compile(MakeJsonDocument(schema, rootUri), options);
        ASSERT_TRUE(compiled) << compiled.error().message;
        EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{{"p0", 1}, {"p511", 2}}));
        const auto invalid = compiled.value().Validate(rad::JsonObject{{"p511", -1}});
        EXPECT_FALSE(invalid);
        ASSERT_EQ(invalid.errors.size(), 1);
        EXPECT_EQ(invalid.errors[0].instancePath, "/p511");
        EXPECT_EQ(invalid.errors[0].schemaPath, "/" + std::string(definitions) + "/shared/minimum");
        EXPECT_EQ(invalid.errors[0].schemaUri, rootUri);

        schema.as_object()
            .at("properties")
            .as_object()
            .emplace("invalid", rad::JsonObject{{"type", 42}});
        const auto malformed = rad::JsonSchema::Compile(MakeJsonDocument(schema, rootUri), options);
        ASSERT_FALSE(malformed);
        EXPECT_EQ(malformed.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(malformed.error().schemaUri, rootUri);
        EXPECT_EQ(malformed.error().schemaPath, "/properties/invalid/type");
    }
}

TEST(JsonSchema, CompilationVisitedDepth)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/visited.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        options.maxCompilationDepth = 1;
        const rad::JsonValue schema = rad::JsonObject{
            {"properties",
             rad::JsonObject{
                 {"shared", rad::JsonObject{{"type", "integer"}}},
                 {"again", rad::JsonObject{{"$ref", "#/properties/shared"}}}}},
        };
        const auto limited = rad::JsonSchema::Compile(MakeJsonDocument(schema, rootUri), options);
        ASSERT_FALSE(limited);
        EXPECT_EQ(limited.error().code, rad::JsonSchemaCompileErrorCode::DepthLimitExceeded);
        EXPECT_EQ(limited.error().schemaUri, rootUri);
        EXPECT_EQ(limited.error().schemaPath, "/properties/shared");
        options.maxCompilationDepth = 2;
        EXPECT_TRUE(rad::JsonSchema::Compile(MakeJsonDocument(schema, rootUri), options));

        const rad::JsonValue cycle = rad::JsonObject{{"$ref", "#"}};
        options.maxCompilationDepth = 0;
        const auto cycleLimited =
            rad::JsonSchema::Compile(MakeJsonDocument(cycle, rootUri), options);
        ASSERT_FALSE(cycleLimited);
        EXPECT_EQ(cycleLimited.error().code, rad::JsonSchemaCompileErrorCode::DepthLimitExceeded);
        EXPECT_EQ(cycleLimited.error().schemaPath, "");
        options.maxCompilationDepth = 1;
        const auto compiledCycle =
            rad::JsonSchema::Compile(MakeJsonDocument(cycle, rootUri), options);
        ASSERT_TRUE(compiledCycle) << compiledCycle.error().message;
        EXPECT_EQ(
            compiledCycle.value().Validate(1).status,
            rad::JsonSchemaValidationStatus::EvaluationCycleDetected);
    }
}

TEST(JsonSchema, DefaultCompilationDepth)
{
    for (const std::string_view keyword : {"allOf", "properties", "items", "dependentSchemas"})
    {
        SCOPED_TRACE(keyword);
        const auto wrap = [keyword](rad::JsonValue child) -> rad::JsonValue
        {
            if (keyword == "allOf")
            {
                return rad::JsonObject{{keyword, rad::JsonArray{std::move(child)}}};
            }
            if (keyword == "properties" || keyword == "dependentSchemas")
            {
                return rad::JsonObject{{keyword, rad::JsonObject{{"child", std::move(child)}}}};
            }
            return rad::JsonObject{{keyword, std::move(child)}};
        };
        rad::JsonValue nested = true;
        for (std::size_t index = 0; index < 128; ++index)
        {
            nested = wrap(std::move(nested));
        }
        rad::JsonSchemaCompileOptions options{.dialect = rad::JsonSchemaDialect::Draft2020_12};
        EXPECT_TRUE(rad::JsonSchema::Compile(MakeJsonDocument(nested), options));
        nested = wrap(std::move(nested));
        const auto limited = rad::JsonSchema::Compile(MakeJsonDocument(nested), options);
        ASSERT_FALSE(limited);
        EXPECT_EQ(limited.error().code, rad::JsonSchemaCompileErrorCode::DepthLimitExceeded);
        options.maxCompilationDepth = 129;
        EXPECT_TRUE(rad::JsonSchema::Compile(MakeJsonDocument(nested), options));
    }
}

TEST(JsonSchema, ErrorDetails)
{
    const rad::JsonSchemaCompileError compileError{
        rad::JsonSchemaCompileErrorCode::InvalidSchema, "https://example.com/schema.json",
        "/properties/value/type", "type must be a known type name"};
    EXPECT_EQ(compileError.code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
    EXPECT_EQ(compileError.schemaUri, "https://example.com/schema.json");
    EXPECT_EQ(compileError.schemaPath, "/properties/value/type");
    EXPECT_EQ(compileError.message, "type must be a known type name");

    const rad::JsonSchemaValidationError validationError{
        "/value", "https://example.com/schema.json", "/properties/value/type", "expected integer"};
    EXPECT_EQ(validationError.instancePath, "/value");
    EXPECT_EQ(validationError.schemaUri, "https://example.com/schema.json");
    EXPECT_EQ(validationError.schemaPath, "/properties/value/type");
    EXPECT_EQ(validationError.message, "expected integer");

    rad::JsonSchemaValidationResult result;
    result.errors.push_back(validationError);
    EXPECT_EQ(result.status, rad::JsonSchemaValidationStatus::Completed);
    EXPECT_FALSE(result);
    EXPECT_EQ(result.errors[0].schemaUri, validationError.schemaUri);
    result.status = rad::JsonSchemaValidationStatus::InternalError;
    result.errors.push_back(
        {validationError.instancePath, validationError.schemaUri, validationError.schemaPath,
         validationError.message});
    EXPECT_FALSE(result);
    EXPECT_EQ(result.errors[1].schemaPath, validationError.schemaPath);
}

TEST(JsonSchema, ReferencedPropertyDiagnostics)
{
    const auto schema = rad::ParseJson(R"json({
        "properties": {"outer": {"$ref": "#/$defs/record"}},
        "$defs": {"record": {"properties": {"absent": true, "a/b~": false, "": false}}}
    })json");
    ASSERT_TRUE(schema);
    const auto compiled = rad::JsonSchema::Compile(MakeJsonDocument(schema.value()));
    ASSERT_TRUE(compiled) << compiled.error().message;

    // Missing properties and instance insertion order must not shift schema locations.
    const rad::JsonObject instance{{"outer", rad::JsonObject{{"", 1}, {"a/b~", 2}}}};
    for (const std::size_t maxErrors : {1U, 64U})
    {
        const auto result = compiled.value().Validate(instance, {.maxErrors = maxErrors});
        EXPECT_EQ(
            result.status, maxErrors == 1 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                          : rad::JsonSchemaValidationStatus::Completed);
        ASSERT_EQ(result.errors.size(), maxErrors == 1 ? 1U : 2U);
        EXPECT_EQ(result.errors[0].instancePath, "/outer/a~1b~0");
        EXPECT_EQ(result.errors[0].schemaPath, "/$defs/record/properties/a~1b~0");
        if (maxErrors > 1)
        {
            EXPECT_EQ(result.errors[1].instancePath, "/outer/");
            EXPECT_EQ(result.errors[1].schemaPath, "/$defs/record/properties/");
        }
    }
}

TEST(JsonSchema, ValidationStatusAndErrorLimits)
{
    rad::JsonSchemaValidationResult empty;
    EXPECT_EQ(empty.status, rad::JsonSchemaValidationStatus::Completed);
    EXPECT_TRUE(empty);
    for (const auto status :
         {rad::JsonSchemaValidationStatus::MaxErrorsReached,
          rad::JsonSchemaValidationStatus::DepthLimitExceeded,
          rad::JsonSchemaValidationStatus::ArrayItemsLimitExceeded,
          rad::JsonSchemaValidationStatus::ObjectPropertiesLimitExceeded,
          rad::JsonSchemaValidationStatus::RegexResourceLimitExceeded,
          rad::JsonSchemaValidationStatus::RegexEvaluationFailed,
          rad::JsonSchemaValidationStatus::InternalError})
    {
        rad::JsonSchemaValidationResult result;
        result.status = status;
        EXPECT_FALSE(result);
        result.errors.push_back({{}, {}, {}, {}});
        EXPECT_FALSE(result);
    }

    const auto compiled = rad::JsonSchema::Compile(
        MakeJsonDocument(rad::JsonObject{{"type", "integer"}}),
        {.dialect = rad::JsonSchemaDialect::Draft2020_12});
    ASSERT_TRUE(compiled);
    const auto valid = compiled.value().Validate(1);
    EXPECT_TRUE(valid);
    EXPECT_EQ(valid.status, rad::JsonSchemaValidationStatus::Completed);
    EXPECT_TRUE(valid.errors.empty());

    for (const std::size_t maxErrors : {0U, 1U, 2U, 64U})
    {
        rad::JsonSchemaValidationOptions options;
        options.maxErrors = maxErrors;
        const auto invalid = compiled.value().Validate("invalid", options);
        EXPECT_FALSE(invalid);
        ASSERT_EQ(invalid.errors.size(), 1);
        EXPECT_EQ(
            invalid.status, maxErrors <= 1 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                           : rad::JsonSchemaValidationStatus::Completed);
        EXPECT_EQ(invalid.errors[0].schemaPath, "/type");
    }

    const auto repeated = rad::JsonSchema::Compile(
        MakeJsonDocument(rad::JsonObject{{"allOf", rad::JsonArray{false, false, false}}}),
        {.dialect = rad::JsonSchemaDialect::Draft2020_12});
    ASSERT_TRUE(repeated);
    for (const std::size_t maxErrors : {0U, 1U, 2U, 3U, 4U, 64U})
    {
        rad::JsonSchemaValidationOptions options;
        options.maxErrors = maxErrors;
        const auto result = repeated.value().Validate(1, options);
        EXPECT_FALSE(result);
        EXPECT_EQ(result.errors.size(), maxErrors <= 1 ? 1 : maxErrors == 2 ? 2 : 3);
        EXPECT_EQ(
            result.status, maxErrors <= 3 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                          : rad::JsonSchemaValidationStatus::Completed);
    }
}

TEST(JsonSchema, ArrayItemsLimit)
{
    const std::string rootUri = "https://example.com/root.json";
    const auto compiled =
        rad::JsonSchema::Compile(MakeJsonDocument(true, rootUri));
    ASSERT_TRUE(compiled) << compiled.error().message;

    const rad::JsonArray wide{1, 2, 3};
    EXPECT_EQ(
        rad::JsonSchemaValidationOptions{}.maxArrayItems,
        std::numeric_limits<std::size_t>::max());
    EXPECT_TRUE(compiled.value().Validate(wide));

    rad::JsonSchemaValidationOptions options;
    options.maxArrayItems = wide.size();
    EXPECT_TRUE(compiled.value().Validate(wide, options));

    options.maxArrayItems = 2;
    options.maxEvaluationDepth = 0;
    const auto rootLimited = compiled.value().Validate(wide, options);
    EXPECT_EQ(rootLimited.status, rad::JsonSchemaValidationStatus::ArrayItemsLimitExceeded);
    ASSERT_EQ(rootLimited.errors.size(), 1);
    EXPECT_TRUE(rootLimited.errors[0].instancePath.empty());
    EXPECT_EQ(rootLimited.errors[0].schemaUri, rootUri);
    EXPECT_TRUE(rootLimited.errors[0].schemaPath.empty());
    EXPECT_EQ(rootLimited.errors[0].message, "instance array exceeds the maxArrayItems limit");

    options.maxArrayItems = 0;
    EXPECT_TRUE(compiled.value().Validate(rad::JsonArray{}, options));
    const auto nested = rad::JsonObject{
        {"value", rad::JsonArray{1}},
    };
    const auto nestedLimited = compiled.value().Validate(nested, options);
    EXPECT_EQ(nestedLimited.status, rad::JsonSchemaValidationStatus::ArrayItemsLimitExceeded);
    ASSERT_EQ(nestedLimited.errors.size(), 1);
    EXPECT_EQ(nestedLimited.errors[0].instancePath, "/value");

    options.maxArrayItems = 2;
    const rad::JsonArray perArrayLimit{
        rad::JsonArray{1, 2},
        rad::JsonArray{3, 4},
    };
    EXPECT_TRUE(compiled.value().Validate(perArrayLimit, options));
}

TEST(JsonSchema, ObjectPropertiesLimit)
{
    const std::string rootUri = "https://example.com/root.json";
    const auto compiled = rad::JsonSchema::Compile(MakeJsonDocument(true, rootUri));
    ASSERT_TRUE(compiled) << compiled.error().message;

    const rad::JsonObject wide{{"first", 1}, {"second", 2}, {"third", 3}};
    EXPECT_EQ(
        rad::JsonSchemaValidationOptions{}.maxObjectProperties,
        std::numeric_limits<std::size_t>::max());
    EXPECT_TRUE(compiled.value().Validate(wide));

    rad::JsonSchemaValidationOptions options;
    options.maxObjectProperties = wide.size();
    EXPECT_TRUE(compiled.value().Validate(wide, options));

    options.maxObjectProperties = 2;
    options.maxEvaluationDepth = 0;
    const auto rootLimited = compiled.value().Validate(wide, options);
    EXPECT_EQ(
        rootLimited.status, rad::JsonSchemaValidationStatus::ObjectPropertiesLimitExceeded);
    ASSERT_EQ(rootLimited.errors.size(), 1);
    EXPECT_TRUE(rootLimited.errors[0].instancePath.empty());
    EXPECT_EQ(rootLimited.errors[0].schemaUri, rootUri);
    EXPECT_TRUE(rootLimited.errors[0].schemaPath.empty());
    EXPECT_EQ(
        rootLimited.errors[0].message,
        "instance object exceeds the maxObjectProperties limit");

    options.maxObjectProperties = 0;
    EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{}, options));
    const auto nested = rad::JsonArray{
        rad::JsonObject{{"value", 1}},
    };
    const auto nestedLimited = compiled.value().Validate(nested, options);
    EXPECT_EQ(
        nestedLimited.status, rad::JsonSchemaValidationStatus::ObjectPropertiesLimitExceeded);
    ASSERT_EQ(nestedLimited.errors.size(), 1);
    EXPECT_EQ(nestedLimited.errors[0].instancePath, "/0");

    options.maxObjectProperties = 1;
    const rad::JsonObject perObjectLimit{
        {"left", rad::JsonObject{{"value", 1}}},
        {"right", rad::JsonObject{{"value", 2}}},
    };
    EXPECT_FALSE(compiled.value().Validate(perObjectLimit, options));
    options.maxObjectProperties = 2;
    EXPECT_TRUE(compiled.value().Validate(perObjectLimit, options));
}

TEST(JsonSchema, TypeUnions)
{
    struct Case
    {
        std::string_view types;
        std::string_view instance;
        bool valid;
    };
    constexpr Case cases[] = {
        {R"json(["integer", "string"])json", "1", true},
        {R"json(["integer", "string"])json", R"json("text")json", true},
        {R"json(["string", "integer"])json", "1.0", true},
        {R"json(["integer", "number"])json", "1", true},
        {R"json(["integer", "number"])json", "1.5", true},
        {R"json(["integer", "string"])json", "1.5", false},
        {R"json(["integer", "string"])json", "[]", false},
    };
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        for (const auto& testCase : cases)
        {
            SCOPED_TRACE(testCase.types);
            SCOPED_TRACE(testCase.instance);
            const auto types = rad::ParseJson(testCase.types);
            const auto instance = rad::ParseJson(testCase.instance);
            ASSERT_TRUE(types);
            ASSERT_TRUE(instance);
            const auto compiled = rad::JsonSchema::Compile(
                MakeJsonDocument(
                    rad::JsonObject{
                        {"properties",
                         rad::JsonObject{{"value", rad::JsonObject{{"type", types.value()}}}}}}),
                {.dialect = dialect});
            ASSERT_TRUE(compiled) << compiled.error().message;
            for (const std::size_t maxErrors : {0U, 1U, 64U})
            {
                rad::JsonSchemaValidationOptions options;
                options.maxErrors = maxErrors;
                const auto result = compiled.value().Validate(
                    rad::JsonObject{{"value", instance.value()}}, options);
                EXPECT_EQ(static_cast<bool>(result), testCase.valid);
                EXPECT_EQ(
                    result.status, !testCase.valid && maxErrors <= 1
                                       ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                       : rad::JsonSchemaValidationStatus::Completed);
                ASSERT_EQ(result.errors.size(), testCase.valid ? 0 : 1);
                if (!testCase.valid)
                {
                    EXPECT_EQ(result.errors[0].instancePath, "/value");
                    EXPECT_EQ(result.errors[0].schemaPath, "/properties/value/type");
                    EXPECT_EQ(result.errors[0].message, "value does not match the required type");
                }
            }
        }
        for (const std::string_view source :
             {R"json(["integer", "unknown"])json", R"json(["integer", 7])json",
              R"json(["integer", "integer"])json", "[]"})
        {
            SCOPED_TRACE(source);
            const auto types = rad::ParseJson(source);
            ASSERT_TRUE(types);
            const auto compiled = rad::JsonSchema::Compile(
                MakeJsonDocument(rad::JsonObject{{"type", types.value()}}), {.dialect = dialect});
            ASSERT_FALSE(compiled);
            EXPECT_EQ(compiled.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
            EXPECT_EQ(compiled.error().schemaPath, "/type");
        }
    }
}

TEST(JsonSchema, DuplicateValues)
{
    struct Case
    {
        rad::JsonArray values;
        bool duplicate;
    };
    const Case cases[] = {
        {{}, false},
        {{1}, false},
        {{nullptr, false, 0, "0"}, false},
        {{"a", "b", "b", "a"}, true},
        {{"a", "b", "b"}, true},
        {{std::int64_t{1}, std::uint64_t{1}, 1.0}, true},
        {{std::uint64_t{1}, 1.0}, true},
        {{-0.0, std::uint64_t{0}}, true},
        {{std::numeric_limits<std::int64_t>::min(), -9223372036854775808.0}, true},
        {{std::numeric_limits<std::int64_t>::max(), 9223372036854775808.0}, false},
        {{std::numeric_limits<std::uint64_t>::max(), 18446744073709551616.0}, false},
        {{std::uint64_t{9007199254740993ULL}, 9007199254740992.0}, false},
        {{rad::JsonArray{1, 2}, rad::JsonArray{1.0, 2.0}}, true},
        {{rad::JsonArray{1, 2}, rad::JsonArray{2, 1}}, false},
        {{rad::JsonObject{{"a", 1}, {"b", rad::JsonArray{2, 3}}},
          rad::JsonObject{{"b", rad::JsonArray{2.0, 3}}, {"a", 1.0}}},
         true},
    };
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/duplicates.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(
                rad::JsonObject{
                    {"properties",
                     rad::JsonObject{{"values", rad::JsonObject{{"uniqueItems", true}}}}}},
                rootUri),
            options);
        ASSERT_TRUE(compiled) << compiled.error().message;
        for (const auto& testCase : cases)
        {
            SCOPED_TRACE(rad::PrettyJson(testCase.values));
            for (const std::size_t minimumSize : {0U, 256U})
            {
                SCOPED_TRACE(minimumSize);
                auto values = testCase.values;
                while (values.size() < minimumSize)
                {
                    values.push_back(rad::JsonObject{{"padding", values.size()}});
                }
                const auto enumeration = rad::JsonSchema::Compile(
                    MakeJsonDocument(rad::JsonObject{{"enum", values}}, rootUri), options);
                const bool rejectEnumeration = dialect == rad::JsonSchemaDialect::Draft7 &&
                                               (values.empty() || testCase.duplicate);
                ASSERT_EQ(static_cast<bool>(enumeration), !rejectEnumeration);
                if (rejectEnumeration)
                {
                    EXPECT_EQ(
                        enumeration.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
                    EXPECT_EQ(enumeration.error().schemaUri, rootUri);
                    EXPECT_EQ(enumeration.error().schemaPath, "/enum");
                    EXPECT_EQ(
                        enumeration.error().message,
                        "enum must be a non-empty array of unique values");
                }
                else
                {
                    if (!values.empty())
                    {
                        EXPECT_TRUE(enumeration.value().Validate(values.front()));
                        EXPECT_TRUE(enumeration.value().Validate(values.back()));
                    }
                    const auto outside = enumeration.value().Validate("outside-enum");
                    EXPECT_FALSE(outside);
                    EXPECT_EQ(outside.status, rad::JsonSchemaValidationStatus::Completed);
                    ASSERT_EQ(outside.errors.size(), 1);
                    EXPECT_EQ(outside.errors[0].schemaPath, "/enum");
                    EXPECT_EQ(outside.errors[0].message, "value is not one of the allowed values");
                }
                const auto result = compiled.value().Validate(rad::JsonObject{{"values", values}});
                EXPECT_EQ(static_cast<bool>(result), !testCase.duplicate)
                    << FormatValidationErrors(result);
                EXPECT_EQ(result.status, rad::JsonSchemaValidationStatus::Completed);
                ASSERT_EQ(result.errors.size(), testCase.duplicate ? 1U : 0U);
                if (testCase.duplicate)
                {
                    constexpr std::string_view prefix = "/values/";
                    const auto& path = result.errors[0].instancePath;
                    ASSERT_TRUE(path.starts_with(prefix)) << path;
                    const auto token = std::string_view(path).substr(prefix.size());
                    std::size_t duplicateIndex = 0;
                    const auto [end, error] =
                        std::from_chars(token.data(), token.data() + token.size(), duplicateIndex);
                    ASSERT_EQ(error, std::errc{}) << path;
                    ASSERT_EQ(end, token.data() + token.size()) << path;
                    ASSERT_LT(duplicateIndex, values.size());
                    const auto equality = rad::JsonSchema::Compile(
                        MakeJsonDocument(
                            rad::JsonObject{{"const", values[duplicateIndex]}}, rootUri),
                        options);
                    ASSERT_TRUE(equality) << equality.error().message;
                    bool repeated = false;
                    for (std::size_t index = 0; index < values.size(); ++index)
                    {
                        if (index == duplicateIndex)
                        {
                            continue;
                        }
                        const auto match = equality.value().Validate(values[index]);
                        ASSERT_EQ(match.status, rad::JsonSchemaValidationStatus::Completed)
                            << FormatValidationErrors(match);
                        if (match)
                        {
                            repeated = true;
                            break;
                        }
                    }
                    EXPECT_TRUE(repeated) << path;
                }
            }
        }
    }
}

TEST(JsonSchema, EmptyEnum)
{
    const rad::JsonValue instances[] = {
        nullptr, false, 1, "value", rad::JsonArray{}, rad::JsonObject{},
    };
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/enum.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"enum", rad::JsonArray{}}}, rootUri), options);
        if (dialect == rad::JsonSchemaDialect::Draft7)
        {
            ASSERT_FALSE(compiled);
            EXPECT_EQ(compiled.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
            EXPECT_EQ(compiled.error().schemaPath, "/enum");
        }
        else
        {
            ASSERT_TRUE(compiled) << compiled.error().message;
            for (const auto& instance : instances)
            {
                for (const std::size_t maxErrors : {0U, 1U, 2U, 64U})
                {
                    const auto result =
                        compiled.value().Validate(instance, {.maxErrors = maxErrors});
                    EXPECT_FALSE(result);
                    EXPECT_EQ(
                        result.status, maxErrors <= 1
                                           ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                           : rad::JsonSchemaValidationStatus::Completed);
                    ASSERT_EQ(result.errors.size(), 1);
                    EXPECT_EQ(result.errors[0].instancePath, "");
                    EXPECT_EQ(result.errors[0].schemaUri, rootUri);
                    EXPECT_EQ(result.errors[0].schemaPath, "/enum");
                    EXPECT_EQ(result.errors[0].message, "value is not one of the allowed values");
                }
            }
            const auto alternative = rad::JsonSchema::Compile(
                MakeJsonDocument(
                    rad::JsonObject{
                        {"anyOf",
                         rad::JsonArray{rad::JsonObject{{"enum", rad::JsonArray{}}}, true}}},
                    rootUri),
                options);
            ASSERT_TRUE(alternative);
            EXPECT_TRUE(alternative.value().Validate(nullptr, {.maxErrors = 1}));
        }
        const auto invalid = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"enum", false}}, rootUri), options);
        ASSERT_FALSE(invalid);
        EXPECT_EQ(invalid.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(invalid.error().schemaPath, "/enum");
    }
}

TEST(JsonSchema, PrefixItemsDefinitions)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/prefix.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto empty = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"prefixItems", rad::JsonArray{}}}, rootUri), options);
        if (dialect != rad::JsonSchemaDialect::Draft2020_12)
        {
            ASSERT_TRUE(empty);
            EXPECT_TRUE(empty.value().Validate(rad::JsonArray{1}));
            continue;
        }
        ASSERT_FALSE(empty);
        EXPECT_EQ(empty.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(empty.error().schemaUri, rootUri);
        EXPECT_EQ(empty.error().schemaPath, "/prefixItems");
        EXPECT_EQ(empty.error().message, "prefixItems must be a non-empty array");

        const auto nested = rad::JsonSchema::Compile(
            MakeJsonDocument(
                rad::JsonObject{
                    {"properties",
                     rad::JsonObject{{"x", rad::JsonObject{{"prefixItems", rad::JsonArray{}}}}}}},
                rootUri),
            options);
        ASSERT_FALSE(nested);
        EXPECT_EQ(nested.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(nested.error().schemaPath, "/properties/x/prefixItems");

        const auto valid = rad::JsonSchema::Compile(
            MakeJsonDocument(
                rad::JsonObject{{"prefixItems", rad::JsonArray{true, false}}}, rootUri),
            options);
        ASSERT_TRUE(valid);
        EXPECT_TRUE(valid.value().Validate(rad::JsonArray{1}));
        EXPECT_FALSE(valid.value().Validate(rad::JsonArray{1, 2}));
    }
}

TEST(JsonSchema, StringLength)
{
    const auto instance = rad::ParseJson(R"json("\u00e9\u732b\ud83d\ude00")json");
    ASSERT_TRUE(instance);
    struct Case
    {
        std::string_view schema;
        std::string_view firstError;
        std::string_view secondError;
    };
    constexpr Case cases[] = {
        {R"json({"type": "string"})json", {}, {}},
        {R"json({"pattern": "^.{3}$"})json", {}, {}},
        {R"json({"pattern": "^.{2}$"})json", "/pattern", {}},
        {R"json({"minLength": 3})json", {}, {}},
        {R"json({"minLength": 4})json", "/minLength", {}},
        {R"json({"maxLength": 3})json", {}, {}},
        {R"json({"maxLength": 2})json", "/maxLength", {}},
        {R"json({"minLength": 3, "maxLength": 3})json", {}, {}},
        {R"json({"minLength": 4, "maxLength": 2})json", "/minLength", "/maxLength"},
        {R"json({"minLength": 4, "pattern": "^other$"})json", "/minLength", "/pattern"},
        {R"json({"maxLength": 2, "pattern": "^other$"})json", "/maxLength", "/pattern"},
    };
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const std::string rootUri = "https://example.com/string-length.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        for (const auto& testCase : cases)
        {
            SCOPED_TRACE(testCase.schema);
            const auto schema = rad::ParseJson(testCase.schema);
            ASSERT_TRUE(schema);
            const auto compiled =
                rad::JsonSchema::Compile(MakeJsonDocument(schema.value(), rootUri), options);
            ASSERT_TRUE(compiled) << compiled.error().message;
            const std::string_view paths[] = {testCase.firstError, testCase.secondError};
            const std::size_t totalErrors = !testCase.secondError.empty()  ? 2
                                            : !testCase.firstError.empty() ? 1
                                                                           : 0;
            for (const std::size_t maxErrors : {0U, 1U, 2U, 64U})
            {
                SCOPED_TRACE(maxErrors);
                const auto result =
                    compiled.value().Validate(instance.value(), {.maxErrors = maxErrors});
                const auto errorLimit = maxErrors == 0 ? 1 : maxErrors;
                const auto expectedErrors = totalErrors > errorLimit ? errorLimit : totalErrors;
                EXPECT_EQ(static_cast<bool>(result), totalErrors == 0);
                EXPECT_EQ(
                    result.status, totalErrors >= errorLimit
                                       ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                       : rad::JsonSchemaValidationStatus::Completed);
                ASSERT_EQ(result.errors.size(), expectedErrors) << FormatValidationErrors(result);
                for (std::size_t index = 0; index < result.errors.size(); ++index)
                {
                    EXPECT_EQ(result.errors[index].instancePath, "");
                    EXPECT_EQ(result.errors[index].schemaUri, rootUri);
                    EXPECT_EQ(result.errors[index].schemaPath, paths[index]);
                }
            }
        }
    }
}

TEST(JsonSchema, DuplicateDiagnostics)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        const std::string rootUri = "https://example.com/duplicates.json";
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(
                rad::JsonObject{
                    {"properties",
                     rad::JsonObject{{"values", rad::JsonObject{{"uniqueItems", true}}}}}},
                rootUri),
            options);
        ASSERT_TRUE(compiled) << compiled.error().message;
        for (const std::size_t minimumSize : {0U, 256U})
        {
            SCOPED_TRACE(minimumSize);
            rad::JsonArray values{1, 2, 1.0};
            while (values.size() < minimumSize)
            {
                values.push_back(rad::JsonObject{{"padding", values.size()}});
            }
            for (const std::size_t maxErrors : {0U, 1U, 2U})
            {
                SCOPED_TRACE(maxErrors);
                rad::JsonSchemaValidationOptions validationOptions;
                validationOptions.maxErrors = maxErrors;
                const auto result = compiled.value().Validate(
                    rad::JsonObject{{"values", values}}, validationOptions);
                EXPECT_FALSE(result);
                EXPECT_EQ(
                    result.status, maxErrors <= 1
                                       ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                       : rad::JsonSchemaValidationStatus::Completed);
                ASSERT_EQ(result.errors.size(), 1);
                EXPECT_EQ(result.errors[0].instancePath, "/values/2");
                EXPECT_EQ(result.errors[0].schemaUri, rootUri);
                EXPECT_EQ(result.errors[0].schemaPath, "/properties/values/uniqueItems");
                EXPECT_EQ(result.errors[0].message, "array items must be unique");
            }
        }
    }
}

TEST(JsonSchema, DuplicateDefinitionDiagnostics)
{
    struct Case
    {
        std::string_view schema;
        std::string_view path;
        std::string_view message;
        rad::JsonSchemaDialect dialect = rad::JsonSchemaDialect::Draft2020_12;
    };
    constexpr Case cases[] = {
        {R"json({"type": ["string", "string"]})json", "/type",
         "type must be a known type name or a non-empty array of type names"},
        {R"json({"required": ["a", "a"]})json", "/required",
         "required property names must be unique"},
        {R"json({"required": [1, 1]})json", "/required", "required property names must be unique"},
        {R"json({"required": ["a", 1]})json", "/required/1",
         "required property name must be a string"},
        {R"json({"dependentRequired": {"a": ["b", "b"]}})json", "/dependentRequired/a",
         "dependent property names must be unique"},
        {R"json({"dependentRequired": {"a": [1, 1]}})json", "/dependentRequired/a",
         "dependent property names must be unique"},
        {R"json({"dependencies": {"a": ["b", "b"]}})json", "/dependencies/a",
         "dependent property names must be unique", rad::JsonSchemaDialect::Draft7},
        {R"json({"dependencies": {"a": [1, 1]}})json", "/dependencies/a",
         "dependent property names must be unique", rad::JsonSchemaDialect::Draft7},
    };
    for (const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.schema);
        const auto schema = rad::ParseJson(testCase.schema);
        ASSERT_TRUE(schema);
        const std::string rootUri = "https://example.com/duplicates.json";
        rad::JsonSchemaCompileOptions options{.dialect = testCase.dialect};
        const auto compiled =
            rad::JsonSchema::Compile(MakeJsonDocument(schema.value(), rootUri), options);
        ASSERT_FALSE(compiled);
        EXPECT_EQ(compiled.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(compiled.error().schemaUri, rootUri);
        EXPECT_EQ(compiled.error().schemaPath, testCase.path);
        EXPECT_EQ(compiled.error().message, testCase.message);
    }
}

TEST(JsonSchema, HashedDuplicateDefinitions)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        rad::JsonSchemaCompileOptions options{.dialect = dialect};
        const auto dependency =
            dialect == rad::JsonSchemaDialect::Draft7 ? "dependencies" : "dependentRequired";
        for (const double value :
             {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        {
            rad::JsonArray names{value, value};
            for (std::size_t index = 0; index < 128; ++index)
            {
                names.push_back(rad::JsonValue("property" + std::to_string(index)));
            }
            const auto required = rad::JsonSchema::Compile(
                MakeJsonDocument(rad::JsonObject{{"required", names}}), options);
            ASSERT_FALSE(required);
            EXPECT_EQ(required.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
            EXPECT_EQ(required.error().schemaPath, std::isnan(value) ? "/required/0" : "/required");
            const auto dependent = rad::JsonSchema::Compile(
                MakeJsonDocument(
                    rad::JsonObject{{dependency, rad::JsonObject{{"trigger", names}}}}),
                options);
            ASSERT_FALSE(dependent);
            EXPECT_EQ(dependent.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
            EXPECT_EQ(
                dependent.error().schemaPath,
                "/" + std::string(dependency) + "/trigger" + (std::isnan(value) ? "/0" : ""));
        }
        rad::JsonArray names;
        for (std::size_t index = 0; index < 128; ++index)
        {
            names.push_back(rad::JsonValue("property" + std::to_string(index)));
        }
        EXPECT_TRUE(
            rad::JsonSchema::Compile(
                MakeJsonDocument(rad::JsonObject{{"required", names}}), options));
        EXPECT_TRUE(
            rad::JsonSchema::Compile(
                MakeJsonDocument(
                    rad::JsonObject{{dependency, rad::JsonObject{{"trigger", names}}}}),
                options));
        names.push_back(names[0]);
        const auto required = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"required", names}}), options);
        ASSERT_FALSE(required);
        EXPECT_EQ(required.error().schemaPath, "/required");
        const auto dependent = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{dependency, rad::JsonObject{{"trigger", names}}}}),
            options);
        ASSERT_FALSE(dependent);
        EXPECT_EQ(dependent.error().schemaPath, "/" + std::string(dependency) + "/trigger");
    }
}

TEST(JsonSchema, EvaluationDepth)
{
    EXPECT_EQ(rad::JsonSchemaValidationOptions{}.maxEvaluationDepth, 128);
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"items", rad::JsonObject{{"$ref", "#"}}}}),
            {.dialect = dialect});
        ASSERT_TRUE(compiled) << compiled.error().message;

        rad::JsonSchemaValidationOptions options;
        options.maxEvaluationDepth = 0;
        EXPECT_TRUE(compiled.value().Validate(1, options));
        const auto rootOnly = compiled.value().Validate(rad::JsonArray{1}, options);
        ASSERT_FALSE(rootOnly);
        ASSERT_EQ(rootOnly.errors.size(), 1);
        EXPECT_EQ(rootOnly.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
        EXPECT_EQ(rootOnly.errors[0].instancePath, "/0");
        EXPECT_EQ(rootOnly.errors[0].schemaPath, "/items");

        options.maxEvaluationDepth = 1;
        const auto referenceLimited = compiled.value().Validate(rad::JsonArray{1}, options);
        ASSERT_FALSE(referenceLimited);
        ASSERT_EQ(referenceLimited.errors.size(), 1);
        EXPECT_EQ(referenceLimited.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
        EXPECT_EQ(referenceLimited.errors[0].schemaPath, "");

        options.maxEvaluationDepth = 2;
        EXPECT_TRUE(compiled.value().Validate(rad::JsonArray{1, 2, 3}, options));

        rad::JsonValue instance = 1;
        for (std::size_t index = 0; index < 64; ++index)
        {
            instance = rad::JsonArray{std::move(instance)};
        }
        EXPECT_TRUE(compiled.value().Validate(instance));
        instance = rad::JsonArray{std::move(instance)};
        const auto defaultLimited = compiled.value().Validate(instance);
        ASSERT_FALSE(defaultLimited);
        ASSERT_EQ(defaultLimited.errors.size(), 1);
        EXPECT_EQ(defaultLimited.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);

        options.maxEvaluationDepth = 130;
        EXPECT_TRUE(compiled.value().Validate(instance, options));
    }
}

TEST(JsonSchema, EvaluationFailurePropagation)
{
    constexpr std::string_view schemas[] = {
        R"json({"allOf": [{"allOf": [true]}]})json",
        R"json({"not": {"allOf": [true]}})json",
        R"json({"anyOf": [{"allOf": [true]}, true]})json",
        R"json({"oneOf": [{"allOf": [true]}, true]})json",
        R"json({"if": {"allOf": [true]}, "then": true, "else": true})json",
        R"json({"contains": {"allOf": [true]}})json",
        R"json({"anyOf": [{"not": {"allOf": [true]}}, true]})json",
    };
    for (const auto source : schemas)
    {
        SCOPED_TRACE(source);
        const auto schema = rad::ParseJson(source);
        ASSERT_TRUE(schema);
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(schema.value()), {.dialect = rad::JsonSchemaDialect::Draft2020_12});
        ASSERT_TRUE(compiled);
        for (const std::size_t maxErrors : {0U, 1U, 2U})
        {
            rad::JsonSchemaValidationOptions options;
            options.maxEvaluationDepth = 1;
            options.maxErrors = maxErrors;
            const auto result = compiled.value().Validate(rad::JsonArray{1}, options);
            EXPECT_FALSE(result);
            ASSERT_EQ(result.errors.size(), 1);
            EXPECT_EQ(result.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
            EXPECT_EQ(result.errors[0].message, "maximum validation depth exceeded");
        }
        EXPECT_EQ(
            compiled.value().Validate(rad::JsonArray{1}).status,
            rad::JsonSchemaValidationStatus::Completed);
    }

    const auto schema =
        rad::ParseJson(R"json({"allOf": [false, {"allOf": [true]}, {"allOf": [false]}]})json");
    ASSERT_TRUE(schema);
    const auto compiled = rad::JsonSchema::Compile(
        MakeJsonDocument(schema.value()), {.dialect = rad::JsonSchemaDialect::Draft2020_12});
    ASSERT_TRUE(compiled);
    for (const std::size_t maxErrors : {0U, 1U, 2U, 3U, 64U})
    {
        rad::JsonSchemaValidationOptions options;
        options.maxEvaluationDepth = 1;
        options.maxErrors = maxErrors;
        const auto result = compiled.value().Validate(1, options);
        EXPECT_FALSE(result);
        ASSERT_EQ(result.errors.size(), maxErrors <= 1 ? 1 : 2);
        EXPECT_EQ(
            result.status, maxErrors <= 1 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                          : rad::JsonSchemaValidationStatus::DepthLimitExceeded);
        EXPECT_EQ(result.errors[0].schemaPath, "/allOf/0");
        if (maxErrors > 1)
        {
            EXPECT_EQ(result.errors.back().schemaPath, "/allOf/1/allOf/0");
            EXPECT_EQ(result.errors.back().message, "maximum validation depth exceeded");
        }
    }
}

TEST(JsonSchema, EvaluationFailureAfterViolations)
{
    struct Case
    {
        std::string_view schema;
        std::string_view instance;
        std::string_view violationPath;
        std::string_view failurePath;
    };
    constexpr Case cases[] = {
        {R"json({"enum": [2], "anyOf": [{"allOf": [true]}, true]})json", "1", "/enum",
         "/anyOf/0/allOf/0"},
        {R"json({"enum": [2], "oneOf": [{"allOf": [true]}, true]})json", "1", "/enum",
         "/oneOf/0/allOf/0"},
        {R"json({"enum": [2], "not": {"allOf": [true]}})json", "1", "/enum", "/not/allOf/0"},
        {R"json({"enum": [2], "if": {"allOf": [true]}, "then": true, "else": true})json", "1",
         "/enum", "/if/allOf/0"},
        {R"json({"minItems": 2, "contains": {"allOf": [true]}})json", "[1]", "/minItems",
         "/contains/allOf/0"},
    };
    for (const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.schema);
        const auto schema = rad::ParseJson(testCase.schema);
        const auto instance = rad::ParseJson(testCase.instance);
        ASSERT_TRUE(schema);
        ASSERT_TRUE(instance);
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(schema.value()), {.dialect = rad::JsonSchemaDialect::Draft2020_12});
        ASSERT_TRUE(compiled) << compiled.error().message;
        for (const std::size_t maxErrors : {0U, 1U, 2U, 3U, 64U})
        {
            SCOPED_TRACE(maxErrors);
            rad::JsonSchemaValidationOptions options;
            options.maxErrors = maxErrors;
            options.maxEvaluationDepth = 1;
            const auto result = compiled.value().Validate(instance.value(), options);
            EXPECT_FALSE(result);
            EXPECT_EQ(
                result.status, maxErrors <= 1
                                   ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                   : rad::JsonSchemaValidationStatus::DepthLimitExceeded);
            ASSERT_EQ(result.errors.size(), maxErrors <= 1 ? 1 : 2);
            EXPECT_EQ(result.errors.front().schemaPath, testCase.violationPath);
            if (maxErrors > 1)
            {
                EXPECT_EQ(result.errors.back().schemaPath, testCase.failurePath);
                EXPECT_EQ(result.errors.back().message, "maximum validation depth exceeded");
            }
        }
        EXPECT_EQ(
            compiled.value().Validate(instance.value()).status,
            rad::JsonSchemaValidationStatus::Completed);
    }
}

TEST(JsonSchema, BranchErrorLimit)
{
    const auto schema = rad::ParseJson(
        R"json({"anyOf": [
            {"type": "integer", "properties": {"child": {"allOf": [true]}}},
            true
        ]})json");
    ASSERT_TRUE(schema);
    const auto compiled = rad::JsonSchema::Compile(
        MakeJsonDocument(schema.value()), {.dialect = rad::JsonSchemaDialect::Draft2020_12});
    ASSERT_TRUE(compiled) << compiled.error().message;

    rad::JsonSchemaValidationOptions options;
    options.maxEvaluationDepth = 2;
    for (const std::size_t maxErrors : {0U, 1U, 2U})
    {
        SCOPED_TRACE(maxErrors);
        options.maxErrors = maxErrors;
        const auto result =
            compiled.value().Validate(rad::JsonObject{{"child", rad::JsonObject{}}}, options);
        EXPECT_TRUE(result);
        EXPECT_EQ(result.status, rad::JsonSchemaValidationStatus::Completed);
        EXPECT_TRUE(result.errors.empty());
    }
    options.maxEvaluationDepth = 3;
    EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{{"child", rad::JsonObject{}}}, options));
}

TEST(JsonSchema, ErrorLimitStopsEvaluation)
{
    struct Case
    {
        std::string_view schema;
        std::string_view instance;
        rad::JsonSchemaDialect dialect = rad::JsonSchemaDialect::Draft2020_12;
    };
    constexpr Case cases[] = {
        {R"json({"allOf": [false, false, {"allOf": [true]}]})json", "1"},
        {R"json({"enum": [2], "const": 3, "allOf": [{"allOf": [true]}]})json", "1"},
        {R"json({"required": ["a", "b"],
                 "properties": {"child": {"allOf": [true]}}})json",
         R"json({"child": {}})json"},
        {R"json({"properties": {"a": false, "b": false, "c": {"allOf": [true]}}})json",
         R"json({"a": 1, "b": 2, "c": {}})json"},
        {R"json({"patternProperties":
                 {"^a$": false, "^b$": false, "^c$": {"allOf": [true]}}})json",
         R"json({"a": 1, "b": 2, "c": {}})json"},
        {R"json({"propertyNames": false, "additionalProperties": {"allOf": [true]}})json",
         R"json({"a": 1, "b": 2})json"},
        {R"json({"additionalProperties": false,
                 "dependentSchemas": {"a": {"allOf": [true]}}})json",
         R"json({"a": 1, "b": 2})json"},
        {R"json({"dependentRequired": {"a": ["x", "y"]},
                 "dependentSchemas": {"a": {"allOf": [true]}}})json",
         R"json({"a": 1})json"},
        {R"json({"dependencies": {"a": ["x", "y"], "b": {"allOf": [true]}}})json",
         R"json({"a": 1, "b": 2})json", rad::JsonSchemaDialect::Draft7},
        {R"json({"unevaluatedProperties":
                 {"type": "object", "properties": {"child": true}}})json",
         R"json({"a": "x", "b": "x", "c": {"child": {}}})json"},
        {R"json({"prefixItems": [false, false, {"allOf": [true]}]})json", "[1, 2, 3]"},
        {R"json({"items": [false, false], "additionalItems": {"allOf": [true]}})json", "[1, 2, 3]",
         rad::JsonSchemaDialect::Draft7},
        {R"json({"items": {"type": "object", "properties": {"child": true}}})json",
         R"json(["x", "x", {"child": {}}])json"},
        {R"json({"minItems": 3, "maxItems": 1, "contains": {"allOf": [true]}})json", "[1, 2]"},
        {R"json({"minItems": 3, "uniqueItems": true, "contains": {"allOf": [true]}})json",
         "[1, 1]"},
        {R"json({"unevaluatedItems":
                 {"type": "object", "properties": {"child": true}}})json",
         R"json(["x", "x", {"child": {}}])json"},
    };
    for (const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.schema);
        const auto schema = rad::ParseJson(testCase.schema);
        const auto instance = rad::ParseJson(testCase.instance);
        ASSERT_TRUE(schema);
        ASSERT_TRUE(instance);
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(schema.value()), {.dialect = testCase.dialect});
        ASSERT_TRUE(compiled) << compiled.error().message;
        for (const std::size_t maxErrors : {0U, 1U, 2U, 3U, 64U})
        {
            SCOPED_TRACE(maxErrors);
            rad::JsonSchemaValidationOptions options;
            options.maxErrors = maxErrors;
            options.maxEvaluationDepth = 1;
            const auto result = compiled.value().Validate(instance.value(), options);
            EXPECT_FALSE(result);
            const std::size_t expectedErrors = maxErrors <= 1 ? 1 : maxErrors == 2 ? 2 : 3;
            ASSERT_EQ(result.errors.size(), expectedErrors) << FormatValidationErrors(result);
            EXPECT_EQ(
                result.status, maxErrors <= 2 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                              : rad::JsonSchemaValidationStatus::DepthLimitExceeded)
                << FormatValidationErrors(result);
            if (maxErrors > 2)
            {
                EXPECT_EQ(result.errors.back().message, "maximum validation depth exceeded");
            }
        }
    }
}

TEST(JsonSchema, SpeculativeBranchErrorLimits)
{
    struct Case
    {
        std::string_view schema;
        std::string_view instance;
        bool valid;
    };
    constexpr Case cases[] = {
        {R"json({"anyOf": [{"allOf": [false, {"allOf": [true]}]}, true]})json", "1", true},
        {R"json({"oneOf": [{"allOf": [false, {"allOf": [true]}]}, true]})json", "1", true},
        {R"json({"not": {"allOf": [false, {"allOf": [true]}]}})json", "1", true},
        {R"json({"if": {"allOf": [false, {"allOf": [true]}]},
                 "then": false, "else": true})json",
         "1", true},
        {R"json({"contains": {"type": "integer", "properties": {"child": true}}})json",
         R"json([{"child": {}}, 1])json", true},
        {R"json({"anyOf": [{"allOf": [false, {"allOf": [true]}]}, false]})json", "1", false},
        {R"json({"allOf": [false, {"anyOf": [false, true]}]})json", "1", false},
    };
    for (const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.schema);
        const auto schema = rad::ParseJson(testCase.schema);
        const auto instance = rad::ParseJson(testCase.instance);
        ASSERT_TRUE(schema);
        ASSERT_TRUE(instance);
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(schema.value()), {.dialect = rad::JsonSchemaDialect::Draft2020_12});
        ASSERT_TRUE(compiled) << compiled.error().message;
        for (const std::size_t maxErrors : {0U, 1U, 2U})
        {
            rad::JsonSchemaValidationOptions options;
            options.maxErrors = maxErrors;
            options.maxEvaluationDepth = 2;
            const auto result = compiled.value().Validate(instance.value(), options);
            EXPECT_EQ(static_cast<bool>(result), testCase.valid) << FormatValidationErrors(result);
            EXPECT_EQ(result.errors.size(), testCase.valid ? 0 : 1);
            EXPECT_EQ(
                result.status, !testCase.valid && maxErrors <= 1
                                   ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                   : rad::JsonSchemaValidationStatus::Completed);
        }
    }
}

TEST(JsonSchema, UnevaluatedItemsDiagnostics)
{
    const auto schema = rad::ParseJson(R"json({"unevaluatedItems": {"type": "integer"}})json");
    ASSERT_TRUE(schema);
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft2019_09, rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const auto compiled =
            rad::JsonSchema::Compile(MakeJsonDocument(schema.value()), {.dialect = dialect});
        ASSERT_TRUE(compiled) << compiled.error().message;
        const auto result = compiled.value().Validate(rad::JsonArray{1, "invalid"});
        ASSERT_FALSE(result);
        ASSERT_EQ(result.errors.size(), 1);
        EXPECT_EQ(result.errors[0].instancePath, "/1");
        EXPECT_EQ(result.errors[0].schemaPath, "/unevaluatedItems/type");

        rad::JsonSchemaValidationOptions options;
        options.maxEvaluationDepth = 0;
        options.maxErrors = 1;
        const auto limited = compiled.value().Validate(rad::JsonArray{1}, options);
        ASSERT_FALSE(limited);
        ASSERT_EQ(limited.errors.size(), 1);
        EXPECT_EQ(limited.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
        EXPECT_EQ(limited.errors[0].instancePath, "/0");
        EXPECT_EQ(limited.errors[0].schemaPath, "/unevaluatedItems");
        EXPECT_EQ(limited.errors[0].message, "maximum validation depth exceeded");

        const auto invalid = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"unevaluatedItems", 42}}), {.dialect = dialect});
        ASSERT_FALSE(invalid);
        EXPECT_EQ(invalid.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
        EXPECT_EQ(invalid.error().schemaPath, "/unevaluatedItems");
    }
    const auto olderDraft = rad::JsonSchema::Compile(
        MakeJsonDocument(rad::JsonObject{{"unevaluatedItems", 42}}),
        {.dialect = rad::JsonSchemaDialect::Draft7});
    ASSERT_TRUE(olderDraft) << olderDraft.error().message;
    EXPECT_TRUE(olderDraft.value().Validate(rad::JsonArray{1, "ignored"}));
}

TEST(JsonSchema, DependenciesCompatibility)
{
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft2019_09, rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));

        // A schema dependency contributes evaluated properties only when it applies.
        {
            const auto schema = rad::ParseJson(R"json({
                "dependencies": {
                    "kind": {"properties": {"kind": true, "size": {"type": "integer"}}}
                },
                "unevaluatedProperties": false})json");
            ASSERT_TRUE(schema);
            const auto compiled =
                rad::JsonSchema::Compile(MakeJsonDocument(schema.value()), {.dialect = dialect});
            ASSERT_TRUE(compiled) << compiled.error().message;
            EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{{"kind", 1}, {"size", 2}}));

            const auto unevaluated = compiled.value().Validate(rad::JsonObject{{"size", 2}});
            ASSERT_EQ(unevaluated.errors.size(), 1) << FormatValidationErrors(unevaluated);
            EXPECT_EQ(unevaluated.errors[0].instancePath, "/size");
            EXPECT_EQ(unevaluated.errors[0].schemaPath, "/unevaluatedProperties");

            const auto mismatched =
                compiled.value().Validate(rad::JsonObject{{"kind", 1}, {"size", "large"}});
            ASSERT_FALSE(mismatched.errors.empty());
            EXPECT_EQ(mismatched.errors[0].instancePath, "/size");
            EXPECT_EQ(mismatched.errors[0].schemaPath, "/dependencies/kind/properties/size/type");
        }

        // Malformed declarations are rejected rather than ignored as an unknown keyword.
        {
            struct Case
            {
                std::string_view schema;
                std::string_view path;
                std::string_view message;
            };
            constexpr Case cases[] = {
                {R"json({"dependencies": 1})json", "/dependencies",
                 "dependencies must be an object"},
                {R"json({"dependencies": {"a": 1}})json", "/dependencies/a",
                 "schema must be an object or boolean"},
                {R"json({"dependencies": {"a": ["b", 1]}})json", "/dependencies/a/1",
                 "dependent property name must be a string"},
            };
            for (const auto& testCase : cases)
            {
                SCOPED_TRACE(testCase.schema);
                const auto schema = rad::ParseJson(testCase.schema);
                ASSERT_TRUE(schema);
                const auto compiled = rad::JsonSchema::Compile(
                    MakeJsonDocument(schema.value()), {.dialect = dialect});
                ASSERT_FALSE(compiled);
                EXPECT_EQ(compiled.error().code, rad::JsonSchemaCompileErrorCode::InvalidSchema);
                EXPECT_EQ(compiled.error().schemaPath, testCase.path);
                EXPECT_EQ(compiled.error().message, testCase.message);
            }
        }

        // A dialect without the applicator vocabulary does not apply dependencies.
        {
            const std::string base = dialect == rad::JsonSchemaDialect::Draft2019_09
                                         ? "https://json-schema.org/draft/2019-09/"
                                         : "https://json-schema.org/draft/2020-12/";
            rad::JsonSchemaCompileOptions options{.dialect = dialect};
            options.documents = {
                MakeJsonDocument(
                    rad::JsonObject{
                        {"$schema", base + "schema"},
                        {"$vocabulary", rad::JsonObject{{base + "vocab/core", true}}}},
                    "https://example.com/core-meta"),
            };
            const auto compiled = rad::JsonSchema::Compile(
                MakeJsonDocument(
                    rad::JsonObject{
                        {"$schema", "https://example.com/core-meta"},
                        {"dependencies", rad::JsonObject{{"a", rad::JsonArray{"b"}}}}}),
                options);
            ASSERT_TRUE(compiled) << compiled.error().message;
            EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{{"a", 1}}));
        }
    }
}

TEST(JsonSchema, AdditionalPropertiesEvaluationDepth)
{
    const rad::JsonValue instance = rad::JsonObject{{"x/~", 1}};
    for (const rad::JsonValue& additional :
         {rad::JsonValue(true), rad::JsonValue(false), rad::JsonValue(rad::JsonObject{})})
    {
        SCOPED_TRACE(rad::PrettyJson(additional));
        const auto compiled = rad::JsonSchema::Compile(
            MakeJsonDocument(rad::JsonObject{{"additionalProperties", additional}}));
        ASSERT_TRUE(compiled) << compiled.error().message;

        {
            // Only an actual additional property requires a child evaluation.
            const rad::JsonSchemaValidationOptions options{.maxEvaluationDepth = 0};
            EXPECT_TRUE(compiled.value().Validate(rad::JsonObject{}, options));
            const auto limited = compiled.value().Validate(instance, options);
            EXPECT_EQ(limited.status, rad::JsonSchemaValidationStatus::DepthLimitExceeded);
            ASSERT_EQ(limited.errors.size(), 1);
            EXPECT_EQ(limited.errors[0].instancePath, "/x~1~0");
            EXPECT_EQ(limited.errors[0].schemaPath, "/additionalProperties");
        }
        {
            // With one child level available, the subschema decides validity.
            const auto result = compiled.value().Validate(instance, {.maxEvaluationDepth = 1});
            EXPECT_EQ(result.status, rad::JsonSchemaValidationStatus::Completed);
            EXPECT_EQ(static_cast<bool>(result), !additional.is_bool() || additional.as_bool());
        }
    }
}

TEST(JsonSchema, AdditionalPropertiesWithoutUnevaluated)
{
    const auto schema = rad::ParseJson(R"json({
        "properties": {"known/~": {"type": "integer"}},
        "patternProperties": {"^p": {"type": "integer"}},
        "additionalProperties": false
    })json");
    ASSERT_TRUE(schema);
    for (const auto dialect :
         {rad::JsonSchemaDialect::Draft7, rad::JsonSchemaDialect::Draft2019_09,
          rad::JsonSchemaDialect::Draft2020_12})
    {
        SCOPED_TRACE(static_cast<int>(dialect));
        const auto compiled =
            rad::JsonSchema::Compile(MakeJsonDocument(schema.value()), {.dialect = dialect});
        ASSERT_TRUE(compiled) << compiled.error().message;
        const rad::JsonValue valid = rad::JsonObject{{"pOne", 1}, {"known/~", 2}};
        {
            // Equal schema and instance sizes do not imply that the names match.
            const auto result = compiled.value().Validate(rad::JsonObject{{"extra", 1}});
            ASSERT_EQ(result.errors.size(), 1);
            EXPECT_EQ(result.errors[0].schemaPath, "/additionalProperties");
        }
        for (const std::size_t maxErrors : {0U, 1U, 64U})
        {
            SCOPED_TRACE(maxErrors);
            rad::JsonSchemaValidationOptions options;
            options.maxErrors = maxErrors;
            EXPECT_TRUE(compiled.value().Validate(valid, options));
            auto invalid = valid;
            invalid.as_object()["extra"] = 3;
            const auto result = compiled.value().Validate(invalid, options);
            EXPECT_FALSE(result);
            ASSERT_EQ(result.errors.size(), 1);
            EXPECT_EQ(
                result.status, maxErrors <= 1 ? rad::JsonSchemaValidationStatus::MaxErrorsReached
                                              : rad::JsonSchemaValidationStatus::Completed);
            EXPECT_EQ(result.errors[0].instancePath, "/extra");
            EXPECT_EQ(result.errors[0].schemaPath, "/additionalProperties");
        }
    }
}

TEST(JsonSchema, FullyDeclaredPropertiesStillEvaluatePatterns)
{
    const auto schema = rad::ParseJson(R"json({
        "properties": {"x": false}, "patternProperties": {"^x": false},
        "additionalProperties": false
    })json");
    ASSERT_TRUE(schema);
    const auto compiled = rad::JsonSchema::Compile(MakeJsonDocument(schema.value()));
    ASSERT_TRUE(compiled) << compiled.error().message;
    const auto result = compiled.value().Validate(rad::JsonObject{{"x", 1}});
    ASSERT_EQ(result.errors.size(), 2);
    EXPECT_EQ(result.errors[0].schemaPath, "/properties/x");
    EXPECT_EQ(result.errors[1].schemaPath, "/patternProperties/^x");
}
