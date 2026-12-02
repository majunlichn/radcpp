#include <rad/IO/File.h>
#include <rad/IO/JsonSchema.h>
#include <rad/System/OS.h>

#include "JsonSchema.test.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>
#include <iostream>
#include <cstddef>

using rad::test::FormatValidationErrors;
using rad::test::MakeJsonDocument;

TEST(JsonSchemaOfficial, ValidateSupportedDrafts)
{
    const auto suiteRoot = rad::os::executable_directory() / "JSON-Schema-Test-Suite";
    ASSERT_TRUE(std::filesystem::is_directory(suiteRoot))
        << "JSON Schema test suite not found: " << suiteRoot.string()
        << ". Rebuild rad_tests to copy the test data.";

    rad::JsonSchemaCompileOptions compileOptions;
    const auto remotes = suiteRoot / "remotes";
    ASSERT_TRUE(std::filesystem::is_directory(remotes)) << remotes.string();
    for (const auto& entry : std::filesystem::recursive_directory_iterator(remotes))
    {
        if (!entry.is_regular_file() || entry.path().extension() != ".json")
        {
            continue;
        }
        const auto text = rad::File::ReadAllText(entry.path());
        ASSERT_TRUE(text) << entry.path().string() << ": " << text.error().message();
        const auto schema = rad::ParseJson(text.value());
        ASSERT_TRUE(schema) << entry.path().string();
        compileOptions.documents.push_back(MakeJsonDocument(
            schema.value(), "http://localhost:1234/" +
                                std::filesystem::relative(entry.path(), remotes).generic_string()));
    }

    struct Suite
    {
        rad::JsonSchemaDialect dialect;
        std::string_view directory;
    };
    constexpr Suite suites[] = {
        {rad::JsonSchemaDialect::Draft7, "draft7"},
        {rad::JsonSchemaDialect::Draft2019_09, "draft2019-09"},
        {rad::JsonSchemaDialect::Draft2020_12, "draft2020-12"},
    };

    // Optional files that need features outside the supported subset. Other optional files
    // run in full, so new upstream files are covered without being listed here.
    constexpr std::string_view unsupportedOptionalFiles[] = {
        // Draft 7 contentMediaType and contentEncoding are annotations, not assertions.
        "content.json",
        // Mixed base drafts are rejected during compilation.
        "cross-draft.json",
        // format is an annotation; the format-assertion vocabulary is unsupported.
        "format-assertion.json",
    };

    for (const auto& suite : suites)
    {
        compileOptions.dialect = suite.dialect;
        const auto testsDirectory = suiteRoot / "tests" / suite.directory;
        ASSERT_TRUE(std::filesystem::is_directory(testsDirectory))
            << "Required JSON Schema draft directory not found: " << testsDirectory.string();
        const auto optionalDirectory = testsDirectory / "optional";
        ASSERT_TRUE(std::filesystem::is_directory(optionalDirectory))
            << "Required JSON Schema optional directory not found: "
            << optionalDirectory.string();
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
        // optional/format/ is not visited: format does not assert instance validity.
        for (const auto& entry : std::filesystem::directory_iterator(optionalDirectory))
        {
            if (entry.is_regular_file() && entry.path().extension() == ".json" &&
                std::find(std::begin(unsupportedOptionalFiles), std::end(unsupportedOptionalFiles),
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
            if (!document || !document.value().is_array())
            {
                ADD_FAILURE() << "Unable to parse test file";
                continue;
            }

            for (const auto& groupValue : document.value().as_array())
            {
                ASSERT_TRUE(groupValue.is_object());
                const auto& group = groupValue.as_object();
                const auto& description = group.at("description").as_string();
                SCOPED_TRACE(std::string(description.data(), description.size()));

                const auto compiled =
                    rad::JsonSchema::Compile(MakeJsonDocument(group.at("schema")), compileOptions);
                if (!compiled)
                {
                    ++failedCompileGroups;
                    ADD_FAILURE() << compiled.error().schemaUri
                                  << compiled.error().schemaPath << ": "
                                  << compiled.error().message;
                    continue;
                }

                for (const auto& testValue : group.at("tests").as_array())
                {
                    const auto& test = testValue.as_object();
                    const auto& testDescription = test.at("description").as_string();
                    SCOPED_TRACE(
                        std::string(testDescription.data(), testDescription.size()));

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
                    EXPECT_EQ(static_cast<bool>(result), expected)
                        << std::format("data: {}\n{}",
                                       rad::PrettyJson(test.at("data")),
                                       FormatValidationErrors(result));
                    EXPECT_TRUE(result.status == rad::JsonSchemaValidationStatus::Completed ||
                                result.status == rad::JsonSchemaValidationStatus::MaxErrorsReached)
                        << FormatValidationErrors(result);
                    rad::JsonSchemaValidationOptions limitedOptions;
                    limitedOptions.maxErrors = 1;
                    const auto limited = compiled.value().Validate(test.at("data"), limitedOptions);
                    EXPECT_EQ(static_cast<bool>(limited), expected)
                        << FormatValidationErrors(limited);
                    EXPECT_EQ(limited.status,
                              expected ? rad::JsonSchemaValidationStatus::Completed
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
            suite.directory, suiteExecutedCases, suiteReferenceCases, suiteOptionalCases,
            failedCompileGroups);
    }
}
