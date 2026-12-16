cmake_minimum_required(VERSION 3.25)

# Setup vcpkg toolchain file automatically.
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE AND DEFINED ENV{VCPKG_ROOT})
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake"
        CACHE FILEPATH "vcpkg toolchain file" FORCE)
endif()
if(DEFINED CMAKE_TOOLCHAIN_FILE)
    cmake_path(NORMAL_PATH CMAKE_TOOLCHAIN_FILE)
endif()
message(STATUS "CMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")

option(RAD_ENABLE_ICU "Enable ICU-backed Unicode case operations" OFF)
set(_rad_vcpkg_manifest_features ${VCPKG_MANIFEST_FEATURES})
if(RAD_ENABLE_ICU)
    list(APPEND _rad_vcpkg_manifest_features icu)
    list(REMOVE_DUPLICATES _rad_vcpkg_manifest_features)
    set(VCPKG_MANIFEST_FEATURES "${_rad_vcpkg_manifest_features}" CACHE STRING
        "vcpkg manifest features" FORCE)
elseif("icu" IN_LIST _rad_vcpkg_manifest_features)
    list(REMOVE_ITEM _rad_vcpkg_manifest_features icu)
    set(VCPKG_MANIFEST_FEATURES "${_rad_vcpkg_manifest_features}" CACHE STRING
        "vcpkg manifest features" FORCE)
endif()

project(radcpp VERSION 0.0.0 LANGUAGES CXX)

set(RAD_PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options
option(RAD_BUILD_TESTS "Build tests" ON)
option(RAD_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(RAD_ENABLE_INSTALL "Enable installation rules" ON)
set(JSON_SCHEMA_TEST_SUITE_ROOT "" CACHE PATH
    "Local JSON Schema test suite root; leave empty to download automatically")

include(GNUInstallDirs)
include(cmake/radCompileOptions.cmake)
include(cmake/radSanitizers.cmake)

get_property(IS_MULTICONFIG_GENERATOR GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

# Set output directories
if(IS_MULTICONFIG_GENERATOR)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/$<CONFIG>")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/$<CONFIG>")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
else()
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Set default install prefix (if not specified by user)
if(WIN32 AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set_property(CACHE CMAKE_INSTALL_PREFIX PROPERTY VALUE "${CMAKE_BINARY_DIR}/install")
    message(STATUS "Setting default install prefix: ${CMAKE_INSTALL_PREFIX}")
endif()

if(RAD_BUILD_TESTS)
    enable_testing()
    find_package(GTest CONFIG REQUIRED)
    include(GoogleTest)
endif()

set(RAD_SOURCES
    src/rad/Application.h
    src/rad/Application.cpp
    src/rad/Container/SmallVector.h
    src/rad/Math/BoundingBox.h
    src/rad/Math/Normal.h
    src/rad/Math/Point.h
    src/rad/Math/Ray.h
    src/rad/Math/Vector.h
    src/rad/Math/Matrix.h
    src/rad/Math/Geometry3D.h
    src/rad/Math/Shapes3D.h
    src/rad/Math/Transform3D.h
    src/rad/Core/Base64.h
    src/rad/Core/Base64.cpp
    src/rad/Core/BFloat16.h
    src/rad/Core/BFloat16.cpp
    src/rad/Core/Crc.h
    src/rad/Core/FilePath.h
    src/rad/Core/FilePath.cpp
    src/rad/Core/Float.h
    src/rad/Core/Float.cpp
    src/rad/Core/Float16.h
    src/rad/Core/Float16.cpp
    src/rad/Core/Float8.h
    src/rad/Core/Float8.cpp
    src/rad/Core/Flags.h
    src/rad/Core/Hash.h
    src/rad/Core/Hash.cpp
    src/rad/Core/Integer.h
    src/rad/Core/IntegerFallback.h
    src/rad/Core/Integer.cpp
    src/rad/Core/Math.h
    src/rad/Core/Memory.h
    src/rad/Core/Memory.cpp
    src/rad/Core/Platform.h
    src/rad/Core/Platform.cpp
    src/rad/Core/Random.h
    src/rad/Core/Random.cpp
    src/rad/Core/Range.h
    src/rad/Core/RefCounted.h
    src/rad/Core/Result.h
    src/rad/Core/Span.h
    src/rad/Core/Sort.h
    src/rad/Core/String.h
    src/rad/Core/String.cpp
    src/rad/Core/TypeTraits.h
    src/rad/Core/Unicode.h
    src/rad/Core/Unicode.cpp
    src/rad/Diagnostics/Exception.h
    src/rad/Diagnostics/Exception.cpp
    src/rad/Diagnostics/StackTrace.h
    src/rad/Diagnostics/StackTrace.cpp
    src/rad/IO/BinaryReader.h
    src/rad/IO/BinaryReader.cpp
    src/rad/IO/BinaryWriter.h
    src/rad/IO/BinaryWriter.cpp
    src/rad/IO/File.h
    src/rad/IO/File.cpp
    src/rad/IO/Image.h
    src/rad/IO/Image.cpp
    src/rad/IO/Json.h
    src/rad/IO/Json.cpp
    src/rad/IO/JsonSchema.h
    src/rad/IO/JsonSchema.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaPaths.h
    src/rad/IO/Private/JsonSchema/JsonSchemaKeywords.h
    src/rad/IO/Private/JsonSchema/JsonSchemaKeywords.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaVocabularies.h
    src/rad/IO/Private/JsonSchema/JsonSchemaVocabularies.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaDialects.h
    src/rad/IO/Private/JsonSchema/JsonSchemaDialects.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaMetaSchemas.h
    src/rad/IO/Private/JsonSchema/JsonSchemaMetaSchemas.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaReferences.h
    src/rad/IO/Private/JsonSchema/JsonSchemaReferences.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaRegex.h
    src/rad/IO/Private/JsonSchema/JsonSchemaRegex.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaValues.h
    src/rad/IO/Private/JsonSchema/JsonSchemaValues.cpp
    src/rad/IO/Private/Zip/ZipEntryName.h
    src/rad/IO/Private/Zip/ZipEntryName.cpp
    src/rad/IO/Private/Zip/ZipEntryTable.h
    src/rad/IO/Private/Zip/ZipEntryTable.cpp
    src/rad/IO/Private/Zip/ZipError.h
    src/rad/IO/Private/Zip/ZipStream.h
    src/rad/IO/Private/Zip/ZipStream.cpp
    src/rad/IO/Logging.h
    src/rad/IO/Logging.cpp
    src/rad/IO/Zip.h
    src/rad/IO/Zip.cpp
    src/rad/System/CpuInfo.h
    src/rad/System/CpuInfo.cpp
    src/rad/System/FileCleaner.h
    src/rad/System/FileCleaner.cpp
    src/rad/System/FileSystem.h
    src/rad/System/FileSystem.cpp
    src/rad/System/OS.h
    src/rad/System/OS.cpp
    src/rad/System/PathGlob.cpp
    src/rad/System/Private/Temporary/TemporaryPath.h
    src/rad/System/Process.h
    src/rad/System/Process.cpp
    src/rad/System/TempDirectory.h
    src/rad/System/TempDirectory.cpp
    src/rad/System/Thread.h
    src/rad/System/Thread.cpp
    src/rad/System/Time.h
    src/rad/System/Time.cpp
)

set(RAD_TEST_SOURCES
    src/rad/TestMain.cpp
    src/rad/Application.test.cpp
    src/rad/Core/Base64.test.cpp
    src/rad/Core/BFloat16.test.cpp
    src/rad/Core/Crc.test.cpp
    src/rad/Core/FilePath.test.cpp
    src/rad/Core/Float.test.cpp
    src/rad/Core/Float8.test.cpp
    src/rad/Core/Flags.test.cpp
    src/rad/Core/Integer.test.cpp
    src/rad/Core/Math.test.cpp
    src/rad/Core/Memory.test.cpp
    src/rad/Core/Platform.test.cpp
    src/rad/Core/Range.test.cpp
    src/rad/Core/Span.test.cpp
    src/rad/Core/Sort.test.cpp
    src/rad/Core/String.test.cpp
    src/rad/Core/Unicode.test.cpp
    src/rad/Diagnostics/Exception.test.cpp
    src/rad/Diagnostics/StackTrace.test.cpp
    src/rad/IO/BinaryReader.test.cpp
    src/rad/IO/BinaryWriter.test.cpp
    src/rad/IO/File.test.cpp
    src/rad/IO/Image.test.cpp
    src/rad/IO/Json.test.cpp
    src/rad/IO/JsonSchema.test.h
    src/rad/IO/JsonSchema.test.cpp
    src/rad/IO/JsonSchemaDialects.test.cpp
    src/rad/IO/JsonSchemaNumbers.test.cpp
    src/rad/IO/JsonSchemaOfficial.test.cpp
    src/rad/IO/JsonSchemaReferences.test.cpp
    src/rad/IO/JsonSchemaRegex.test.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaReferences.test.cpp
    src/rad/IO/Private/JsonSchema/JsonSchemaValues.test.cpp
    src/rad/IO/Private/Zip/ZipEntryName.test.cpp
    src/rad/IO/Private/Zip/ZipEntryTable.test.cpp
    src/rad/IO/Logging.test.cpp
    src/rad/IO/Zip.test.cpp
    src/rad/Math/BoundingBox.test.cpp
    src/rad/Math/Matrix.test.cpp
    src/rad/Math/Normal.test.cpp
    src/rad/Math/Point.test.cpp
    src/rad/Math/Ray.test.cpp
    src/rad/Math/Geometry3D.test.cpp
    src/rad/Math/Shapes3D.test.cpp
    src/rad/Math/Transform3D.test.cpp
    src/rad/Math/Vector.test.cpp
    src/rad/System/CpuInfo.test.cpp
    src/rad/System/FileCleaner.test.cpp
    src/rad/System/OS.test.cpp
    src/rad/System/PathGlob.test.cpp
    src/rad/System/Process.test.cpp
    src/rad/System/TempDirectory.test.cpp
    src/rad/System/Thread.test.cpp
    src/rad/System/Time.test.cpp
)

add_library(pcg_cpp INTERFACE)
target_include_directories(pcg_cpp
    INTERFACE
        "${RAD_PROJECT_ROOT}/thirdparty/pcg-cpp/include"
)

add_library(stb INTERFACE)
target_include_directories(stb
    INTERFACE
        "${RAD_PROJECT_ROOT}/thirdparty/stb/include"
)

add_library(rad STATIC)
add_library(rad::rad ALIAS rad)

set(RAD_JSON_SCHEMA_METASCHEMAS
    thirdparty/json-schema/draft7/schema.json
    thirdparty/json-schema/draft2019-09/schema.json
    thirdparty/json-schema/draft2019-09/meta/core.json
    thirdparty/json-schema/draft2019-09/meta/applicator.json
    thirdparty/json-schema/draft2019-09/meta/validation.json
    thirdparty/json-schema/draft2019-09/meta/meta-data.json
    thirdparty/json-schema/draft2019-09/meta/format.json
    thirdparty/json-schema/draft2019-09/meta/content.json
    thirdparty/json-schema/draft2020-12/schema.json
    thirdparty/json-schema/draft2020-12/meta/core.json
    thirdparty/json-schema/draft2020-12/meta/applicator.json
    thirdparty/json-schema/draft2020-12/meta/unevaluated.json
    thirdparty/json-schema/draft2020-12/meta/validation.json
    thirdparty/json-schema/draft2020-12/meta/meta-data.json
    thirdparty/json-schema/draft2020-12/meta/format-annotation.json
    thirdparty/json-schema/draft2020-12/meta/content.json
)
set(RAD_JSON_SCHEMA_METASCHEMA_ENTRIES "")
foreach(schema IN LISTS RAD_JSON_SCHEMA_METASCHEMAS)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${RAD_PROJECT_ROOT}/${schema}")
    file(READ "${RAD_PROJECT_ROOT}/${schema}" schema_text)
    string(JSON schema_uri GET "${schema_text}" "$id")
    string(REGEX REPLACE "#$" "" schema_uri "${schema_uri}")
    string(APPEND RAD_JSON_SCHEMA_METASCHEMA_ENTRIES
        "    {\"${schema_uri}\", R\"radjson(${schema_text})radjson\"},\n")
endforeach()
configure_file(
    cmake/radJsonSchemaMetaSchemas.h.in
    "${CMAKE_CURRENT_BINARY_DIR}/generated/JsonSchemaMetaSchemasData.h"
    @ONLY
)

target_sources(rad PRIVATE ${RAD_SOURCES})
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}/src/rad FILES ${RAD_SOURCES})

find_package(Imath CONFIG REQUIRED)
find_package(Backward CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(boost_algorithm CONFIG REQUIRED)
find_package(boost_container CONFIG REQUIRED)
find_package(boost_crc CONFIG REQUIRED)
find_package(boost_exception CONFIG REQUIRED)
find_package(boost_filesystem CONFIG REQUIRED)
find_package(boost_hash2 CONFIG REQUIRED)
find_package(boost_json CONFIG REQUIRED)
find_package(boost_locale CONFIG REQUIRED)
find_package(boost_nowide CONFIG REQUIRED)
find_package(boost_outcome CONFIG REQUIRED)
find_package(boost_process CONFIG REQUIRED)
find_package(boost_smart_ptr CONFIG REQUIRED)
find_package(boost_unordered CONFIG REQUIRED)
find_package(boost_url CONFIG REQUIRED)
find_package(CpuFeatures CONFIG REQUIRED)
find_package(minizip-ng CONFIG REQUIRED)
if(RAD_ENABLE_ICU)
    find_package(ICU REQUIRED COMPONENTS uc)
endif()
if(WIN32)
    find_package(boost_stacktrace_windbg CONFIG REQUIRED)
    set(RAD_STACKTRACE_BACKEND Boost::stacktrace_windbg)
else()
    find_package(boost_stacktrace_basic CONFIG REQUIRED)
    set(RAD_STACKTRACE_BACKEND Boost::stacktrace_basic)
endif()
find_package(pystring CONFIG REQUIRED)
find_package(pcre2 CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(xxHash CONFIG REQUIRED)

target_include_directories(rad
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
)

target_link_libraries(rad
    PRIVATE Boost::algorithm
    PUBLIC Boost::container
    PUBLIC Boost::crc
    PUBLIC Boost::exception
    PRIVATE Boost::filesystem
    PRIVATE Boost::hash2
    PUBLIC Boost::json
    PRIVATE Boost::locale
    PRIVATE Boost::nowide
    PUBLIC Boost::outcome
    PRIVATE Boost::process
    PRIVATE Boost::unordered
    PRIVATE Boost::url
    PRIVATE Backward::Backward
    PUBLIC CpuFeatures::cpu_features
    PRIVATE MINIZIP::minizip-ng
    PUBLIC ${RAD_STACKTRACE_BACKEND}
    PRIVATE "$<BUILD_INTERFACE:pcg_cpp>"
    PUBLIC Boost::smart_ptr
    PRIVATE pystring::pystring
    PRIVATE PCRE2::8BIT
    PUBLIC spdlog::spdlog
    PRIVATE "$<BUILD_INTERFACE:stb>"
    PRIVATE Threads::Threads
    PUBLIC Imath::Imath
    PUBLIC Eigen3::Eigen
    PUBLIC xxHash::xxhash
)

target_compile_definitions(rad PUBLIC "RAD_ENABLE_ICU=$<BOOL:${RAD_ENABLE_ICU}>")
if(RAD_ENABLE_ICU)
    target_link_libraries(rad PRIVATE ICU::uc)
endif()

if(DEFINED RAD_ENABLE_MEMORY_TRACKING)
    if(RAD_ENABLE_MEMORY_TRACKING)
        target_compile_definitions(rad PUBLIC RAD_ENABLE_MEMORY_TRACKING=1)
    else()
        target_compile_definitions(rad PUBLIC RAD_ENABLE_MEMORY_TRACKING=0)
    endif()
endif()

if(WIN32)
    target_link_libraries(rad PRIVATE bcrypt advapi32 pathcch shell32 ole32 uuid)
    target_compile_definitions(rad
        PUBLIC NOMINMAX=1
        PUBLIC WIN32_LEAN_AND_MEAN=1
        PUBLIC _WIN32_WINNT=0x0A00
    )
    target_compile_options(rad
        PUBLIC "$<$<CXX_COMPILER_ID:MSVC>:/utf-8>"
        PUBLIC "$<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>"
    )
elseif(UNIX)
    target_compile_definitions(rad PRIVATE _FILE_OFFSET_BITS=64)
endif()

if(RAD_BUILD_TESTS)
    if(NOT "${JSON_SCHEMA_TEST_SUITE_ROOT}" STREQUAL "")
        get_filename_component(JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED
            "${JSON_SCHEMA_TEST_SUITE_ROOT}" ABSOLUTE)
    else()
        include(FetchContent)
        FetchContent_Declare(json_schema_test_suite
            GIT_REPOSITORY https://github.com/json-schema-org/JSON-Schema-Test-Suite.git
            # Pin the current main commit to keep builds and regressions reproducible.
            GIT_TAG c03f61e290a7f2d36f31ec16d2570c391c594797
            GIT_SHALLOW TRUE
            GIT_SUBMODULES ""
        )
        FetchContent_MakeAvailable(json_schema_test_suite)
        set(JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED "${json_schema_test_suite_SOURCE_DIR}")
    endif()

    if(NOT IS_DIRECTORY "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}/validation/tests"
       OR NOT EXISTS "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}/LICENSE"
       OR IS_DIRECTORY "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}/LICENSE")
        message(FATAL_ERROR
            "Invalid JSON Schema test suite source directory: "
            "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}\n"
            "Expected validation/tests/ directory and a LICENSE file.")
    endif()

    add_executable(rad_tests)
    target_sources(rad_tests PRIVATE ${RAD_TEST_SOURCES})
    source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}/src/rad FILES ${RAD_TEST_SOURCES})
    target_link_libraries(rad_tests
        PRIVATE rad
        PRIVATE Boost::unordered
        PRIVATE GTest::gtest
    )
    if(MSVC)
        target_compile_options(rad_tests PRIVATE /bigobj)
    endif()
    set_target_properties(rad_tests PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>"
    )
    add_custom_command(TARGET rad_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -rf
            "$<TARGET_FILE_DIR:rad_tests>/JSON-Schema-Test-Suite"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}/validation/tests"
            "$<TARGET_FILE_DIR:rad_tests>/JSON-Schema-Test-Suite/validation/tests"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${JSON_SCHEMA_TEST_SUITE_ROOT_RESOLVED}/LICENSE"
            "$<TARGET_FILE_DIR:rad_tests>/JSON-Schema-Test-Suite/LICENSE"
        COMMENT "Copying the JSON Schema test suite"
        VERBATIM
    )
    gtest_discover_tests(rad_tests)
endif()

if(RAD_BUILD_BENCHMARKS)
    add_executable(rad_jsonschema_bench
        benchmarks/JsonSchemaBenchmark.cpp
        benchmarks/JsonSchemaBenchmarkCases.h
        benchmarks/JsonSchemaBenchmarkCases.cpp
    )
    source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks"
        FILES
            benchmarks/JsonSchemaBenchmark.cpp
            benchmarks/JsonSchemaBenchmarkCases.h
            benchmarks/JsonSchemaBenchmarkCases.cpp
    )
    target_link_libraries(rad_jsonschema_bench PRIVATE rad::rad)
    target_compile_definitions(rad_jsonschema_bench PRIVATE
        RAD_BENCHMARK_BUILD_CONFIG="$<CONFIG>"
    )
    set_target_properties(rad_jsonschema_bench PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:rad_jsonschema_bench>"
    )
endif()

if(RAD_ENABLE_INSTALL)
    include(CMakePackageConfigHelpers)

    install(
        TARGETS rad
        EXPORT radTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    install(
        DIRECTORY "${RAD_PROJECT_ROOT}/src/rad/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/rad"
        FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.test.h" EXCLUDE
            PATTERN "Private" EXCLUDE
    )

    install(
        FILES
            thirdparty/json-schema/LICENSE
            thirdparty/json-schema/README.md
        DESTINATION "${CMAKE_INSTALL_DATADIR}/rad/json-schema"
    )

    set(RAD_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/rad")

    install(
        EXPORT radTargets
        NAMESPACE rad::
        DESTINATION "${RAD_INSTALL_CMAKEDIR}"
    )

    configure_package_config_file(
        cmake/radConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/radConfig.cmake"
        INSTALL_DESTINATION "${RAD_INSTALL_CMAKEDIR}"
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/radConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )

    install(
        FILES
            "${CMAKE_CURRENT_BINARY_DIR}/radConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/radConfigVersion.cmake"
        DESTINATION "${RAD_INSTALL_CMAKEDIR}"
    )
endif()

# https://cmake.org/cmake/help/latest/prop_gbl/USE_FOLDERS.html
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
