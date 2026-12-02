#include "JsonSchemaReferences.h"
#include "JsonSchemaKeywords.h"
#include "JsonSchemaMetaSchemas.h"

#include <boost/url.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <optional>
#include <utility>
#include <vector>

namespace rad::detail
{
namespace
{

[[nodiscard]] std::string_view StringView(const JsonString& value)
{
    return {value.data(), value.size()};
}

[[nodiscard]] std::optional<std::string> DecodePointerToken(std::string_view token)
{
    std::string decoded;
    for (std::size_t index = 0; index < token.size(); ++index)
    {
        if (token[index] != '~')
        {
            decoded += token[index];
            continue;
        }
        if (++index == token.size() || (token[index] != '0' && token[index] != '1'))
        {
            return std::nullopt;
        }
        decoded += token[index] == '0' ? '~' : '/';
    }
    return decoded;
}

[[nodiscard]] bool IsAnchor(std::string_view value, JsonSchemaDialect dialect)
{
    const auto isLetter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    if (value.empty() || (!isLetter(value.front()) &&
                          !(dialect == JsonSchemaDialect::Draft2020_12 && value.front() == '_')))
    {
        return false;
    }
    return std::all_of(value.begin() + 1, value.end(),
                       [&](char c)
                       {
                           return isLetter(c) || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                                  c == '.' ||
                                  (dialect != JsonSchemaDialect::Draft2020_12 && c == ':');
                       });
}

class ReferenceIndexBuilder
{
public:
    using Targets = JsonSchemaStringMap<JsonSchemaReferences::Resolution>;
    using Target = JsonSchemaReferences::Target;

    ReferenceIndexBuilder(std::vector<Ref<const JsonDocument>>& root,
                          std::vector<std::string>& uris,
                          JsonSchemaStringMap<std::string>& schemaResources,
                          JsonSchemaStringMap<JsonSchemaVocabularyProfile>& profiles,
                          JsonSchemaStringMap<JsonSchemaCompileError>& profileErrors,
                          const JsonSchemaReferences& references,
                          JsonSchemaDialectResolver& dialectResolver,
                          const JsonSchemaVocabularyProfile& rootProfile,
                          const JsonSchemaCompileOptions& options, JsonSchemaDialect dialect,
                          std::size_t maxDepth) :
        m_root(root),
        m_uris(uris),
        m_schemaResources(schemaResources),
        m_profiles(profiles),
        m_profileErrors(profileErrors),
        m_graph(references),
        m_dialectResolver(dialectResolver),
        m_rootProfile(rootProfile),
        m_options(options),
        m_dialect(dialect),
        m_maxDepth(maxDepth)
    {
    }

    [[nodiscard]] Result<Targets, JsonSchemaCompileError> Build()
    {
        if (!PrepareRegistry())
        {
            return Failure(std::move(*m_error));
        }
        // References may turn locations under otherwise unknown keywords into schemas.
        std::vector<std::string> discoveredPaths;
        for (;;)
        {
            m_resources.clear();
            m_anchors.clear();
            m_dynamicAnchors.clear();
            m_scopes.clear();
            m_references.clear();
            m_documentErrors.clear();
            m_profiles.clear();
            m_profileErrors.clear();
            for (std::size_t index = 0; index < m_uris.size(); ++index)
            {
                const auto path = ChildPath("", std::to_string(index));
                const auto base = m_uris[index].empty() ? "rad-schema://document/" : m_uris[index];
                Register(m_resources, base, path, path);
                Index(m_root[index]->Root(), path, base, 0);
                DeferDocumentError();
            }
            if (m_error)
            {
                break;
            }
            // Rebuild ancestor-first so newly discovered resources replace stale scopes.
            std::sort(discoveredPaths.begin(), discoveredPaths.end());
            for (const auto& path : discoveredPaths)
            {
                Index(*FindJsonSchemaValue(m_root, path), path, ParentScope(path), 1);
                DeferDocumentError();
            }
            if (m_error)
            {
                break;
            }
            const auto previousSize = discoveredPaths.size();
            const auto previousDocuments = m_uris.size();
            for (const auto& source : m_references)
            {
                const auto target = Resolve(source);
                if (!target || m_scopes.contains(target->path))
                {
                    continue;
                }
                if (std::find(discoveredPaths.begin(), discoveredPaths.end(), target->path) ==
                    discoveredPaths.end())
                {
                    discoveredPaths.push_back(target->path);
                }
            }
            if (discoveredPaths.size() == previousSize && m_uris.size() == previousDocuments)
            {
                break;
            }
        }

        Targets targets;
        for (const auto& source : m_references)
        {
            if (m_error)
            {
                break;
            }
            const auto target = Resolve(source);
            if (target)
            {
                targets.emplace(ChildPath(source.path, source.keyword), Success(*target));
            }
            else if (!m_error)
            {
                auto error = *m_resolutionError;
                if (!m_publicResolutionError)
                {
                    error.schemaUri = m_graph.SchemaUri(error.schemaPath);
                    error.schemaPath = m_graph.SchemaPath(error.schemaPath);
                }
                targets.emplace(ChildPath(source.path, source.keyword), Failure(std::move(error)));
            }
        }
        if (m_error)
        {
            return Failure(std::move(*m_error));
        }
        if (m_dialect != JsonSchemaDialect::Draft7)
        {
            for (const auto& [path, base] : m_scopes)
            {
                auto uri = boost::urls::url(base);
                uri.remove_fragment();
                if (const auto resource = m_resources.find(std::string(uri.buffer()));
                    resource != m_resources.end())
                {
                    m_schemaResources.emplace(path, resource->second);
                }
            }
        }
        return Success(std::move(targets));
    }

private:
    [[nodiscard]] static std::string DocumentPath(std::string_view path)
    {
        return std::string(path.substr(0, path.find('/', 1)));
    }

    void DeferDocumentError()
    {
        if (m_error && DocumentPath(m_error->schemaPath) != "/0")
        {
            const auto path = DocumentPath(m_error->schemaPath);
            m_documentErrors.emplace(path, std::move(*m_error));
            m_error.reset();
        }
    }

    struct RegistryEntry
    {
        const JsonDocument* document;
        std::string retrievalUri;
    };

    struct PendingReference
    {
        std::string path;
        std::string_view keyword;
    };

    [[nodiscard]] std::optional<std::string> DocumentUri(std::string_view text)
    {
        const auto parsed = boost::urls::parse_uri(text);
        if (!parsed || parsed->has_fragment())
        {
            Error("/0", "retrieval URIs must be absolute and fragment-free");
            return std::nullopt;
        }
        boost::urls::url uri(*parsed);
        uri.normalize();
        return std::string(uri.buffer());
    }

    [[nodiscard]] bool PrepareRegistry()
    {
        if (!m_uris[0].empty())
        {
            const auto uri = DocumentUri(m_uris[0]);
            if (!uri)
            {
                return false;
            }
            m_uris[0] = *uri;
        }
        for (const auto& document : m_options.documents)
        {
            const auto uri = DocumentUri(document->Uri());
            if (!uri)
            {
                return false;
            }
            if (*uri == m_uris[0] ||
                !m_registry.emplace(*uri, RegistryEntry{document.get(), *uri}).second)
            {
                Error("/0", "duplicate retrieval URI in schema document registry");
                return false;
            }
        }
        for (const auto& document : m_options.documents)
        {
            auto retrieval = boost::urls::url(document->Uri());
            retrieval.normalize();
            m_resources.clear();
            m_anchors.clear();
            m_dynamicAnchors.clear();
            m_scopes.clear();
            m_references.clear();
            m_profiles.clear();
            m_profileErrors.clear();
            m_cataloging = true;
            Index(document->Root(), "/1", std::string(retrieval.buffer()), 0);
            m_cataloging = false;
            // Identifier errors are reported if this document becomes reachable.
            m_error.reset();
            for (const auto& [uri, path] : m_resources)
            {
                const auto [found, inserted] = m_registry.emplace(
                    uri, RegistryEntry{document.get(), std::string(retrieval.buffer())});
                if (!inserted && found->second.document != document.get())
                {
                    Error("/0", "conflicting document identifiers in schema registry");
                    return false;
                }
            }
        }
        return true;
    }

    void Error(std::string_view path, std::string message,
               JsonSchemaCompileErrorCode code = JsonSchemaCompileErrorCode::InvalidSchema)
    {
        if (!m_error)
        {
            m_error = JsonSchemaCompileError{code, {}, std::string(path), std::move(message)};
        }
    }

    [[nodiscard]] std::optional<boost::urls::url> ResolveUri(std::string_view text,
                                                             std::string_view base,
                                                             std::string_view path,
                                                             bool reference = false)
    {
        const auto error = [&](std::string message)
        {
            if (reference)
            {
                m_resolutionError =
                    JsonSchemaCompileError{JsonSchemaCompileErrorCode::InvalidSchema, {},
                                           std::string(path), std::move(message)};
            }
            else
            {
                Error(path, std::move(message));
            }
        };
        const auto parsed = boost::urls::parse_uri_reference(text);
        if (!parsed)
        {
            error("invalid URI reference");
            return std::nullopt;
        }
        boost::urls::url result(base);
        const auto resolved = result.resolve(*parsed);
        if (!resolved)
        {
            error("unable to resolve URI reference: " + resolved.error().message());
            return std::nullopt;
        }
        result.normalize();
        return result;
    }

    void Register(std::unordered_map<std::string, std::string>& table, std::string uri,
                  const std::string& path, std::string_view keywordPath)
    {
        if (!m_cataloging && &table == &m_resources)
        {
            const auto registered = m_registry.find(uri);
            if (registered != m_registry.end())
            {
                const auto end = path.find('/', 1);
                const auto token =
                    std::string_view(path).substr(1, end == std::string::npos ? end : end - 1);
                std::size_t index = 0;
                const auto [next, error] =
                    std::from_chars(token.data(), token.data() + token.size(), index);
                if (error == std::errc{} && next == token.data() + token.size() &&
                    index < m_uris.size() && m_uris[index] != registered->second.retrievalUri)
                {
                    Error(keywordPath, "schema resource conflicts with a registered document");
                    return;
                }
            }
        }
        const auto [entry, inserted] = table.emplace(std::move(uri), path);
        if (!inserted && entry->second != path)
        {
            Error(keywordPath, "duplicate schema resource identifier or anchor");
        }
    }

    void Index(const JsonValue& schema, const std::string& path, std::string base,
               std::size_t depth)
    {
        if (m_error || m_scopes.contains(path))
        {
            return;
        }
        if (depth > m_maxDepth)
        {
            Error(path, "maximum schema depth exceeded",
                  JsonSchemaCompileErrorCode::DepthLimitExceeded);
            return;
        }
        auto profile = ParentProfile(path);
        if (!schema.is_object())
        {
            if (path.find('/', 1) == std::string::npos && !schema.is_bool())
            {
                Error(path, "schema must be an object or boolean");
                return;
            }
            m_scopes.emplace(path, std::move(base));
            m_profiles.emplace(path, profile);
            return;
        }
        const auto& object = schema.as_object();
        const bool ignoredSiblings =
            m_dialect == JsonSchemaDialect::Draft7 && object.contains("$ref");
        if (!ignoredSiblings)
        {
            if (const auto* id = object.if_contains("$id"))
            {
                const auto keywordPath = ChildPath(path, "$id");
                if (!id->is_string())
                {
                    Error(keywordPath, "$id must be a URI-reference string");
                    return;
                }
                auto uri = ResolveUri(StringView(id->as_string()), base, keywordPath);
                if (!uri)
                {
                    return;
                }
                const auto fragment = uri->fragment();
                if (!fragment.empty() &&
                    (m_dialect != JsonSchemaDialect::Draft7 || !IsAnchor(fragment, m_dialect)))
                {
                    Error(keywordPath, "invalid $id fragment for this dialect");
                    return;
                }
                auto previous = boost::urls::url(base);
                previous.remove_fragment();
                base = std::string(uri->buffer());
                if (!fragment.empty())
                {
                    Register(m_anchors, base, path, keywordPath);
                }
                uri->remove_fragment();
                if (fragment.empty() || uri->buffer() != previous.buffer())
                {
                    Register(m_resources, std::string(uri->buffer()), path, keywordPath);
                }
            }
            if (m_dialect != JsonSchemaDialect::Draft7)
            {
                for (const std::string_view keyword : {"$anchor", "$dynamicAnchor"})
                {
                    if (keyword == "$dynamicAnchor" && m_dialect != JsonSchemaDialect::Draft2020_12)
                    {
                        continue;
                    }
                    const auto* anchor = object.if_contains(keyword);
                    if (anchor == nullptr)
                    {
                        continue;
                    }
                    const auto keywordPath = ChildPath(path, keyword);
                    if (!anchor->is_string() ||
                        !IsAnchor(StringView(anchor->as_string()), m_dialect))
                    {
                        Error(keywordPath,
                              std::string(keyword) + " must be a valid plain-name identifier");
                        return;
                    }
                    auto uri = boost::urls::url(base);
                    uri.set_fragment(StringView(anchor->as_string()));
                    uri.normalize();
                    Register(m_anchors, std::string(uri.buffer()), path, keywordPath);
                    if (keyword == "$dynamicAnchor")
                    {
                        Register(m_dynamicAnchors, std::string(uri.buffer()), path, keywordPath);
                    }
                }
            }
        }
        m_scopes.emplace(path, base);
        if (!ignoredSiblings)
        {
            if (const auto* declared = object.if_contains("$schema"))
            {
                const auto keywordPath = ChildPath(path, "$schema");
                if (!declared->is_string())
                {
                    m_profileErrors.emplace(path, PublicError(
                        JsonSchemaCompileErrorCode::InvalidSchema, keywordPath,
                        "$schema must be a string"));
                    return;
                }
                const bool resourceRoot =
                    path.find('/', 1) == std::string::npos || object.contains("$id");
                if (m_dialect != JsonSchemaDialect::Draft7 && !resourceRoot)
                {
                    m_profileErrors.emplace(
                        path, PublicError(JsonSchemaCompileErrorCode::InvalidSchema, keywordPath,
                                          "$schema must be declared at a resource root"));
                    return;
                }
                auto selected = m_dialectResolver.Resolve(
                    StringView(declared->as_string()), m_graph.SchemaUri(path),
                    m_graph.SchemaPath(keywordPath));
                if (!selected)
                {
                    m_profileErrors.emplace(path, std::move(selected.error()));
                    return;
                }
                if (selected.value().dialect != m_dialect)
                {
                    if (!m_cataloging)
                    {
                        m_profileErrors.emplace(path, PublicError(
                            JsonSchemaCompileErrorCode::UnsupportedFeature, keywordPath,
                            "mixed base schema drafts are not supported"));
                        return;
                    }
                }
                else
                {
                    profile = selected.value();
                }
            }
        }
        m_profiles.emplace(path, profile);
        if (object.contains("$ref"))
        {
            m_references.push_back({path, "$ref"});
        }
        if (m_dialect == JsonSchemaDialect::Draft2019_09 && object.contains("$recursiveRef"))
        {
            m_references.push_back({path, "$recursiveRef"});
        }
        if (m_dialect == JsonSchemaDialect::Draft2020_12 && object.contains("$dynamicRef"))
        {
            m_references.push_back({path, "$dynamicRef"});
        }

        for (const auto& description : JsonSchemaChildKeywords())
        {
            if ((ignoredSiblings && !description.retainedBesideDraft7Ref) ||
                !profile.IsKeywordEnabled(description.name))
            {
                continue;
            }
            const auto* value = object.if_contains(description.name);
            if (value == nullptr)
            {
                continue;
            }
            ForEachJsonSchemaChild(*value, ChildPath(path, description.name),
                                   description.Shape(m_dialect),
                                   [&](const JsonValue& child, std::string childPath, bool)
                                   { Index(child, childPath, base, depth + 1); });
        }
    }

    [[nodiscard]] std::string ParentScope(std::string path) const
    {
        for (;;)
        {
            const auto end = path.rfind('/');
            path = end == std::string::npos ? "" : path.substr(0, end);
            if (const auto found = m_scopes.find(path); found != m_scopes.end())
            {
                return found->second;
            }
        }
    }

    [[nodiscard]] JsonSchemaVocabularyProfile ParentProfile(std::string path) const
    {
        for (;;)
        {
            const auto end = path.rfind('/');
            if (end == std::string::npos)
            {
                return m_rootProfile;
            }
            path.resize(end);
            if (const auto found = m_profiles.find(path); found != m_profiles.end())
            {
                return found->second;
            }
        }
    }

    [[nodiscard]] JsonSchemaCompileError PublicError(JsonSchemaCompileErrorCode code,
                                                     std::string_view path,
                                                     std::string message) const
    {
        return {code, m_graph.SchemaUri(path), m_graph.SchemaPath(path), std::move(message)};
    }

    [[nodiscard]] Target AnchorTarget(const std::string& path, const boost::urls::url& uri,
                                      std::string_view keyword) const
    {
        const bool dynamic =
            keyword == "$dynamicRef" && m_dynamicAnchors.contains(std::string(uri.buffer()));
        return {path, dynamic ? std::string(uri.fragment()) : ""};
    }

    [[nodiscard]] std::optional<Target> Resolve(const PendingReference& source)
    {
        m_resolutionError.reset();
        m_publicResolutionError = false;
        if (const auto* error = m_graph.ProfileError(source.path))
        {
            m_resolutionError = *error;
            m_publicResolutionError = true;
            return std::nullopt;
        }
        if (const auto failed = m_documentErrors.find(DocumentPath(source.path));
            failed != m_documentErrors.end())
        {
            m_resolutionError = failed->second;
            return std::nullopt;
        }
        const auto keywordPath = ChildPath(source.path, source.keyword);
        const auto* schema = FindJsonSchemaValue(m_root, source.path);
        const auto& reference = schema->as_object().at(source.keyword);
        if (!reference.is_string())
        {
            m_resolutionError =
                JsonSchemaCompileError{JsonSchemaCompileErrorCode::InvalidSchema, {},
                                       keywordPath, std::string(source.keyword) + " must be a string"};
            return std::nullopt;
        }
        auto uri =
            ResolveUri(StringView(reference.as_string()), m_scopes.at(source.path),
                       keywordPath, true);
        if (!uri)
        {
            return std::nullopt;
        }
        if (source.keyword == "$recursiveRef" && StringView(reference.as_string()) != "#")
        {
            m_resolutionError = JsonSchemaCompileError{
                JsonSchemaCompileErrorCode::UnsupportedFeature, {}, keywordPath,
                "$recursiveRef supports only the value \"#\""};
            return std::nullopt;
        }
        const auto fragment = uri->fragment();
        const auto anchor = m_anchors.find(std::string(uri->buffer()));
        if (anchor != m_anchors.end())
        {
            if (const auto* error = m_graph.ProfileError(anchor->second))
            {
                m_resolutionError = *error;
                m_publicResolutionError = true;
                return std::nullopt;
            }
            if (const auto failed = m_documentErrors.find(DocumentPath(anchor->second));
                failed != m_documentErrors.end())
            {
                m_resolutionError = failed->second;
                return std::nullopt;
            }
            return AnchorTarget(anchor->second, *uri, source.keyword);
        }
        uri->remove_fragment();
        const auto resource = m_resources.find(std::string(uri->buffer()));
        if (resource == m_resources.end())
        {
            const auto document = m_registry.find(std::string(uri->buffer()));
            if (document != m_registry.end())
            {
                // Retain the supplied document; resolution never performs I/O or copies JSON.
                const auto& entry = document->second;
                if (std::find(m_uris.begin(), m_uris.end(), entry.retrievalUri) == m_uris.end())
                {
                    m_root.emplace_back(entry.document);
                    m_uris.push_back(entry.retrievalUri);
                }
            }
            else if (const auto text = FindJsonSchemaMetaSchema(uri->buffer()))
            {
                const auto identifier = std::string(uri->buffer());
                if (std::find(m_uris.begin(), m_uris.end(), identifier) == m_uris.end())
                {
                    auto parsed = JsonDocument::Parse(*text);
                    if (!parsed)
                    {
                        m_error = JsonSchemaCompileError{
                            JsonSchemaCompileErrorCode::InvalidJson, {}, keywordPath,
                            "invalid bundled meta-schema " + identifier + ": " +
                                parsed.error().message()};
                        return std::nullopt;
                    }
                    parsed.value()->SetUri(identifier);
                    m_root.push_back(std::move(parsed.value()));
                    m_uris.push_back(identifier);
                }
            }
            m_resolutionError = JsonSchemaCompileError{
                JsonSchemaCompileErrorCode::UnsupportedFeature, {}, keywordPath,
                "schema document is not registered: " + std::string(uri->buffer())};
            return std::nullopt;
        }
        if (const auto failed = m_documentErrors.find(DocumentPath(resource->second));
            failed != m_documentErrors.end())
        {
            m_resolutionError = failed->second;
            return std::nullopt;
        }
        if (const auto* error = m_graph.ProfileError(resource->second))
        {
            m_resolutionError = *error;
            m_publicResolutionError = true;
            return std::nullopt;
        }
        if (!fragment.empty() && fragment.front() != '/')
        {
            auto canonical = boost::urls::url(m_scopes.at(resource->second));
            canonical.set_fragment(fragment);
            canonical.normalize();
            const auto named = m_anchors.find(std::string(canonical.buffer()));
            if (named != m_anchors.end())
            {
                if (const auto* error = m_graph.ProfileError(named->second))
                {
                    m_resolutionError = *error;
                    m_publicResolutionError = true;
                    return std::nullopt;
                }
                return AnchorTarget(named->second, canonical, source.keyword);
            }
            m_resolutionError =
                JsonSchemaCompileError{JsonSchemaCompileErrorCode::InvalidSchema, {},
                                       keywordPath,
                                       std::string(source.keyword) + " anchor does not exist"};
            return std::nullopt;
        }
        const auto targetPath = resource->second + fragment;
        if (const auto* error = m_graph.ProfileError(targetPath))
        {
            m_resolutionError = *error;
            m_publicResolutionError = true;
            return std::nullopt;
        }
        if (FindJsonSchemaValue(m_root, targetPath) == nullptr)
        {
            m_resolutionError = JsonSchemaCompileError{
                JsonSchemaCompileErrorCode::InvalidSchema, {}, keywordPath,
                std::string(source.keyword) +
                    " target does not exist or has an invalid JSON Pointer"};
            return std::nullopt;
        }
        return Target{targetPath, {}};
    }

    std::vector<Ref<const JsonDocument>>& m_root;
    std::vector<std::string>& m_uris;
    JsonSchemaStringMap<std::string>& m_schemaResources;
    JsonSchemaStringMap<JsonSchemaVocabularyProfile>& m_profiles;
    JsonSchemaStringMap<JsonSchemaCompileError>& m_profileErrors;
    const JsonSchemaReferences& m_graph;
    JsonSchemaDialectResolver& m_dialectResolver;
    JsonSchemaVocabularyProfile m_rootProfile;
    const JsonSchemaCompileOptions& m_options;
    std::unordered_map<std::string, RegistryEntry> m_registry;
    std::unordered_map<std::string, JsonSchemaCompileError> m_documentErrors;
    JsonSchemaDialect m_dialect;
    std::size_t m_maxDepth;
    std::unordered_map<std::string, std::string> m_resources;
    std::unordered_map<std::string, std::string> m_anchors;
    std::unordered_map<std::string, std::string> m_dynamicAnchors;
    std::unordered_map<std::string, std::string> m_scopes;
    std::vector<PendingReference> m_references;
    std::optional<JsonSchemaCompileError> m_error;
    std::optional<JsonSchemaCompileError> m_resolutionError;
    bool m_cataloging = false;
    bool m_publicResolutionError = false;
}; // class ReferenceIndexBuilder

} // namespace

void AppendPathToken(std::string& path, std::string_view token)
{
    path += '/';
    for (auto escape = token.find_first_of("~/"); escape != std::string_view::npos;
         escape = token.find_first_of("~/"))
    {
        path.append(token.substr(0, escape));
        path.append(token[escape] == '~' ? "~0" : "~1", 2);
        token.remove_prefix(escape + 1);
    }
    path.append(token);
}

std::string ChildPath(std::string_view path, std::string_view token)
{
    std::string child;
    child.reserve(path.size() + 1 + token.size());
    child.append(path);
    AppendPathToken(child, token);
    return child;
}

const JsonValue* FindJsonSchemaValue(const JsonValue& root, std::string_view pointer)
{
    const JsonValue* value = &root;
    if (!pointer.empty() && pointer.front() != '/')
    {
        return nullptr;
    }
    for (std::size_t begin = 1; begin <= pointer.size();)
    {
        const auto end = pointer.find('/', begin);
        const auto token = DecodePointerToken(
            pointer.substr(begin, end == std::string_view::npos ? end : end - begin));
        if (!token)
        {
            return nullptr;
        }
        if (value->is_object())
        {
            value = value->as_object().if_contains(*token);
        }
        else if (value->is_array())
        {
            std::size_t index = 0;
            const auto [next, error] =
                std::from_chars(token->data(), token->data() + token->size(), index);
            value = !token->empty() && (token->size() == 1 || token->front() != '0') &&
                            error == std::errc{} && next == token->data() + token->size() &&
                            index < value->as_array().size()
                        ? &value->as_array()[index]
                        : nullptr;
        }
        else
        {
            return nullptr;
        }
        if (value == nullptr)
        {
            return nullptr;
        }
        if (end == std::string_view::npos)
        {
            break;
        }
        begin = end + 1;
    }
    return value;
}

const JsonValue* FindJsonSchemaValue(std::span<const Ref<const JsonDocument>> documents,
                                     std::string_view pointer)
{
    if (pointer.empty() || pointer.front() != '/')
    {
        return nullptr;
    }
    const auto end = pointer.find('/', 1);
    const auto token = pointer.substr(1, end == std::string_view::npos ? end : end - 1);
    std::size_t index = 0;
    const auto [next, error] = std::from_chars(token.data(), token.data() + token.size(), index);
    if (token.empty() || (token.size() > 1 && token.front() == '0') || error != std::errc{} ||
        next != token.data() + token.size() || index >= documents.size() || !documents[index])
    {
        return nullptr;
    }
    return FindJsonSchemaValue(documents[index]->Root(), end == std::string_view::npos
                                                             ? std::string_view{}
                                                             : pointer.substr(end));
}

Result<JsonSchemaReferences, JsonSchemaCompileError> JsonSchemaReferences::Compile(
    const Ref<const JsonDocument>& document, JsonSchemaDialect dialect, std::size_t maxDepth,
    const JsonSchemaCompileOptions& options)
{
    if (!document)
    {
        return Failure(JsonSchemaCompileError{
            JsonSchemaCompileErrorCode::InvalidSchema, {}, {}, "root schema document is null"});
    }
    for (const auto& registered : options.documents)
    {
        if (!registered)
        {
            return Failure(JsonSchemaCompileError{JsonSchemaCompileErrorCode::InvalidSchema,
                                                  document->Uri(),
                                                  {},
                                                  "registered schema document is null"});
        }
    }
    const auto& schema = document->Root();
    JsonSchemaDialectResolver resolver(*document, options, dialect, maxDepth);
    JsonSchemaVocabularyProfile rootProfile{dialect};
    const auto* declared = schema.is_object() ? schema.as_object().if_contains("$schema") : nullptr;
    if (declared != nullptr)
    {
        if (!declared->is_string())
        {
            return Failure(JsonSchemaCompileError{JsonSchemaCompileErrorCode::InvalidSchema,
                                                  document->Uri(), "/$schema",
                                                  "$schema must be a string"});
        }
        auto selected = resolver.Resolve(StringView(declared->as_string()));
        if (!selected)
        {
            return Failure(std::move(selected.error()));
        }
        rootProfile = selected.value();
    }
    JsonSchemaReferences references;
    references.m_dialect = rootProfile.dialect;
    references.m_documents.push_back(document);
    references.m_uris.push_back(document->Uri());
    ReferenceIndexBuilder builder(references.m_documents, references.m_uris,
                                  references.m_schemaResources, references.m_profiles,
                                  references.m_profileErrors, references, resolver, rootProfile,
                                  options, rootProfile.dialect, maxDepth);
    auto targets = builder.Build();
    if (!targets)
    {
        auto error = std::move(targets.error());
        error.schemaUri = references.SchemaUri(error.schemaPath);
        error.schemaPath = references.SchemaPath(error.schemaPath);
        return Failure(std::move(error));
    }
    references.m_targets = std::move(targets.value());
    // Document storage stays stable when handles or the compiled graph move.
    for (auto& [path, resolution] : references.m_targets)
    {
        if (resolution)
        {
            auto& target = resolution.value();
            target.schema = FindJsonSchemaValue(references.m_documents, target.path);
        }
    }
    if (rootProfile.dialect == JsonSchemaDialect::Draft2020_12)
    {
        for (const auto& [path, resource] : references.m_schemaResources)
        {
            const auto* value = FindJsonSchemaValue(references.m_documents, path);
            if (value == nullptr || !value->is_object())
            {
                continue;
            }
            const auto* anchor = value->as_object().if_contains("$dynamicAnchor");
            if (anchor != nullptr && anchor->is_string())
            {
                references.m_dynamicAnchors[resource].emplace(
                    StringView(anchor->as_string()), path);
            }
        }
    }
    return Success(std::move(references));
}

const std::vector<Ref<const JsonDocument>>& JsonSchemaReferences::Documents() const
{
    return m_documents;
}

std::string JsonSchemaReferences::SchemaPath(std::string_view path) const
{
    const auto end = path.find('/', 1);
    return end == std::string_view::npos ? "" : std::string(path.substr(end));
}

std::string JsonSchemaReferences::SchemaUri(std::string_view path) const
{
    const auto end = path.find('/', 1);
    const auto token = path.substr(1, end == std::string_view::npos ? end : end - 1);
    std::size_t index = 0;
    const auto [next, error] = std::from_chars(token.data(), token.data() + token.size(), index);
    return error == std::errc{} && next == token.data() + token.size() && index < m_uris.size()
               ? m_uris[index]
               : "";
}

const JsonSchemaReferences::Resolution* JsonSchemaReferences::Find(
    std::string_view referencePath) const
{
    const auto found = m_targets.find(referencePath);
    return found == m_targets.end() ? nullptr : &found->second;
}

const std::string* JsonSchemaReferences::Resource(std::string_view schemaPath) const
{
    const auto found = m_schemaResources.find(schemaPath);
    return found == m_schemaResources.end() ? nullptr : &found->second;
}

bool JsonSchemaReferences::HasRecursiveAnchor(std::string_view resourcePath) const
{
    const auto* schema = FindJsonSchemaValue(m_documents, resourcePath);
    if (schema == nullptr || !schema->is_object())
    {
        return false;
    }
    const auto* anchor = schema->as_object().if_contains("$recursiveAnchor");
    return anchor != nullptr && anchor->is_bool() && anchor->as_bool();
}

const JsonSchemaReferences::Anchors* JsonSchemaReferences::DynamicAnchors(
    std::string_view resourcePath) const
{
    const auto found = m_dynamicAnchors.find(resourcePath);
    return found == m_dynamicAnchors.end() ? nullptr : &found->second;
}

JsonSchemaDialect JsonSchemaReferences::Dialect() const
{
    return m_dialect;
}

const JsonSchemaVocabularyProfile* JsonSchemaReferences::Profile(std::string_view schemaPath) const
{
    if (m_uniformProfile)
    {
        return &*m_uniformProfile;
    }
    const auto found = m_profiles.find(schemaPath);
    return found == m_profiles.end() ? nullptr : &found->second;
}

void JsonSchemaReferences::ShareUniformProfile()
{
    m_uniformProfile.reset();
    if (!m_profiles.empty() &&
        std::all_of(m_profiles.begin(), m_profiles.end(), [this](const auto& entry)
                    { return entry.second == m_profiles.begin()->second; }))
    {
        m_uniformProfile = m_profiles.begin()->second;
    }
}

void JsonSchemaReferences::SetPatterns(Patterns patterns)
{
    m_patterns = std::move(patterns);
}

bool JsonSchemaReferences::CachePropertyPaths(const JsonObject& properties, std::string_view path)
{
    if (properties.empty())
    {
        return true;
    }
    if (!m_propertyPaths)
    {
        m_propertyPaths = std::make_unique<PropertyPathMap>();
    }
    auto& paths = (*m_propertyPaths)[&properties];
    paths.reserve(properties.size());
    for (const auto& property : properties)
    {
        const auto found = m_profiles.find(ChildPath(path, property.key()));
        if (found == m_profiles.end())
        {
            return false;
        }
        paths.push_back(&found->first);
    }
    return true;
}

std::span<const std::string* const>
JsonSchemaReferences::PropertyPaths(const JsonObject& properties) const
{
    if (m_propertyPaths)
    {
        const auto found = m_propertyPaths->find(&properties);
        if (found != m_propertyPaths->end())
        {
            return found->second;
        }
    }
    return {};
}

const JsonSchemaRegex* JsonSchemaReferences::FindPattern(std::string_view schemaPath) const
{
    const auto found = m_patterns.find(schemaPath);
    return found == m_patterns.end() ? nullptr : &found->second;
}

void JsonSchemaReferences::SetDivisors(Divisors divisors)
{
    std::sort(divisors.begin(), divisors.end(),
              [](const Divisor& left, const Divisor& right)
              { return std::less<const JsonValue*>{}(left.value, right.value); });
    m_divisors = std::move(divisors);
}

const JsonSchemaDecimalNumber* JsonSchemaReferences::FindDivisor(const JsonValue& value) const
{
    const auto found = std::lower_bound(
        m_divisors.begin(), m_divisors.end(), &value,
        [](const Divisor& divisor, const JsonValue* key)
        { return std::less<const JsonValue*>{}(divisor.value, key); });
    return found != m_divisors.end() && found->value == &value ? &found->number : nullptr;
}

void JsonSchemaReferences::SetEvaluationRequirements(EvaluationRequirements requirements)
{
    m_evaluationRequirements = requirements;
}

JsonSchemaReferences::EvaluationRequirements JsonSchemaReferences::Requirements() const noexcept
{
    return m_evaluationRequirements;
}

const JsonSchemaCompileError* JsonSchemaReferences::ProfileError(std::string_view schemaPath) const
{
    std::string_view path = schemaPath;
    for (;;)
    {
        if (const auto found = m_profileErrors.find(path); found != m_profileErrors.end())
        {
            return &found->second;
        }
        const auto end = path.rfind('/');
        if (end == std::string_view::npos)
        {
            return nullptr;
        }
        path = path.substr(0, end);
    }
}

} // namespace rad::detail
