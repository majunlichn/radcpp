#include <rad/IO/File.h>
#include <rad/IO/JsonSchema.h>
#include <rad/System/OS.h>

#include "JsonSchema.test.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <format>
#include <iterator>
#include <string>
#include <string_view>
#include <cstddef>
#include <iostream>
#include <vector>

using rad::test::FormatValidationErrors;
using rad::test::MakeJsonDocument;

[[nodiscard]] std::string_view ToStringView(const rad::JsonString& value)
{
    return {value.data(), value.size()};
}

[[nodiscard]] bool IsCompatible(std::string_view constraints, int dialect)
{
    if (constraints.empty())
    {
        return true;
    }
    bool compatible = true;
    for (std::size_t begin = 0; begin < constraints.size();)
    {
        const auto comma = constraints.find(',', begin);
        auto constraint = constraints.substr(
            begin, comma == std::string_view::npos ? comma : comma - begin);
        std::string_view operation;
        if (constraint.starts_with("<="))
        {
            operation = "<=";
            constraint.remove_prefix(2);
        }
        else if (constraint.starts_with('='))
        {
            operation = "=";
            constraint.remove_prefix(1);
        }
        int version = 0;
        const auto parsed =
            std::from_chars(constraint.data(), constraint.data() + constraint.size(), version);
        EXPECT_TRUE(
            parsed.ec == std::errc{} && parsed.ptr == constraint.data() + constraint.size())
            << "Invalid compatibility constraint: " << constraints;
        if (operation == "<=")
        {
            compatible = dialect <= version;
        }
        else if (operation == "=")
        {
            compatible = dialect == version;
        }
        else
        {
            compatible = dialect >= version;
        }
        if (dialect <= version)
        {
            break;
        }
        if (comma == std::string_view::npos)
        {
            break;
        }
        begin = comma + 1;
    }
    return compatible;
}

TEST(JsonSchemaOfficial, ValidateSupportedDrafts)
{
    const auto suiteRoot = rad::os::executable_directory() / "JSON-Schema-Test-Suite";
    ASSERT_TRUE(std::filesystem::is_directory(suiteRoot))
        << "JSON Schema test suite not found: " << suiteRoot.string()
        << ". Rebuild rad_tests to copy the test data.";

    struct Suite
    {
        rad::JsonSchemaDialect dialect;
        int version;
        std::string_view name;
    };
    constexpr Suite suites[] = {
        {rad::JsonSchemaDialect::Draft7, 7, "draft7"},
        {rad::JsonSchemaDialect::Draft2019_09, 2019, "draft2019-09"},
        {rad::JsonSchemaDialect::Draft2020_12, 2020, "draft2020-12"},
    };

    // Optional files that need features outside the supported subset. Other optional files
    // run in full, so new upstream files are covered without being listed here.
    constexpr std::string_view unsupportedOptionalFiles[] = {
        // Numeric precision beyond the JSON value representation is not retained.
        "bignum.json",
        // Draft 7 contentMediaType and contentEncoding are annotations, not assertions.
        "content.json",
        // Mixed base drafts are rejected during compilation.
        "cross-draft.json",
        // PCRE2 is not fully compatible with ECMAScript regular expressions.
        "ecmascript-regex.json",
        // format is an annotation; the format-assertion vocabulary is unsupported.
        "format-assertion.json",
    };

    for (const auto& suite : suites)
    {
        const auto testsDirectory = suiteRoot / "validation" / "tests";
        ASSERT_TRUE(std::filesystem::is_directory(testsDirectory))
            << "Required JSON Schema validation directory not found: " << testsDirectory.string();
        const auto optionalDirectory = testsDirectory / "optional";
        ASSERT_TRUE(std::filesystem::is_directory(optionalDirectory))
            << "Required JSON Schema optional directory not found: " << optionalDirectory.string();
        std::size_t suiteExecutedCases = 0;
        std::size_t suiteReferenceCases = 0;
        std::size_t suiteOptionalCases = 0;
        std::size_t failedCompileGroups = 0;

        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(testsDirectory))
        {
            if (entry.is_regular_file() && entry.path().extension() == ".json")
            {
                files.push_back(entry.path());
            }
        }
        for (const auto& entry : std::filesystem::directory_iterator(optionalDirectory))
        {
            if (entry.is_regular_file() && entry.path().extension() == ".json" &&
                std::find(
                    std::begin(unsupportedOptionalFiles), std::end(unsupportedOptionalFiles),
                    entry.path().filename().string()) == std::end(unsupportedOptionalFiles))
            {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());

        for (const auto& file : files)
        {
            SCOPED_TRACE(file.string());
            const bool referenceFile = file.filename() == "ref.json";
            const bool optionalFile = file.parent_path() == optionalDirectory;
            const auto text = rad::File::ReadAllText(file);
            if (!text)
            {
                ADD_FAILURE() << "Unable to read test file: " << text.error().message();
                continue;
            }
            const auto document = rad::ParseJson(text.value());
            if (!document || !document.value().is_object())
            {
                ADD_FAILURE() << "Unable to parse test file";
                continue;
            }

            const auto* groups = document.value().as_object().if_contains("tests");
            if (groups == nullptr || !groups->is_array())
            {
                ADD_FAILURE() << "Test file has no tests array";
                continue;
            }
            for (const auto& groupValue : groups->as_array())
            {
                ASSERT_TRUE(groupValue.is_object());
                const auto& group = groupValue.as_object();
                const auto& description = group.at("description").as_string();
                SCOPED_TRACE(std::string(description.data(), description.size()));

                if (const auto* compatibility = group.if_contains("compatibility");
                    compatibility != nullptr &&
                    !IsCompatible(ToStringView(compatibility->as_string()), suite.version))
                {
                    continue;
                }
                if (const auto* tags = group.if_contains("tags"))
                {
                    const auto formatAssertion = std::find_if(
                        tags->as_array().begin(), tags->as_array().end(),
                        [](const rad::JsonValue& tag)
                        { return tag.as_string() == "format-assertion"; });
                    if (formatAssertion != tags->as_array().end())
                    {
                        continue;
                    }
                }

                rad::JsonSchemaCompileOptions compileOptions{.dialect = suite.dialect};
                if (const auto* externalSchemas = group.if_contains("externalSchemas"))
                {
                    ASSERT_TRUE(externalSchemas->is_object());
                    for (const auto& external : externalSchemas->as_object())
                    {
                        compileOptions.documents.push_back(
                            MakeJsonDocument(external.value(), external.key()));
                    }
                }
                const auto compiled =
                    rad::JsonSchema::Compile(MakeJsonDocument(group.at("schema")), compileOptions);
                if (!compiled)
                {
                    ++failedCompileGroups;
                    ADD_FAILURE() << compiled.error().schemaUri << compiled.error().schemaPath
                                  << ": " << compiled.error().message;
                    continue;
                }

                for (const auto& testValue : group.at("tests").as_array())
                {
                    const auto& test = testValue.as_object();
                    const auto& testDescription = test.at("description").as_string();
                    SCOPED_TRACE(std::string(testDescription.data(), testDescription.size()));

                    const bool expected = test.at("valid").as_bool();
                    const auto result = compiled.value().Validate(test.at("data"));
                    ++suiteExecutedCases;
                    if (referenceFile)
                    {
                        ++suiteReferenceCases;
                    }
                    if (optionalFile)
                    {
                        ++suiteOptionalCases;
                    }
                    EXPECT_EQ(static_cast<bool>(result), expected) << std::format(
                        "data: {}\n{}", rad::PrettyJson(test.at("data")),
                        FormatValidationErrors(result));
                    EXPECT_TRUE(
                        result.status == rad::JsonSchemaValidationStatus::Completed ||
                        result.status == rad::JsonSchemaValidationStatus::MaxErrorsReached)
                        << FormatValidationErrors(result);
                    rad::JsonSchemaValidationOptions limitedOptions;
                    limitedOptions.maxErrors = 1;
                    const auto limited = compiled.value().Validate(test.at("data"), limitedOptions);
                    EXPECT_EQ(static_cast<bool>(limited), expected)
                        << FormatValidationErrors(limited);
                    EXPECT_EQ(
                        limited.status, expected
                                            ? rad::JsonSchemaValidationStatus::Completed
                                            : rad::JsonSchemaValidationStatus::MaxErrorsReached)
                        << FormatValidationErrors(limited);
                    EXPECT_LE(limited.errors.size(), 1);
                }
            }
        }
        EXPECT_GT(suiteExecutedCases, 0) << testsDirectory.string();
        EXPECT_GT(suiteReferenceCases, 0) << testsDirectory.string() << "\\ref.json";
        EXPECT_GT(suiteOptionalCases, 0) << optionalDirectory.string();
        std::cout << std::format(
            "[ SCHEMA   ] {:<12} {:>4} cases, {:>2} reference, {:>3} optional, "
            "{} unexpected compile failures\n",
            suite.name, suiteExecutedCases, suiteReferenceCases, suiteOptionalCases,
            failedCompileGroups);
    }
}
