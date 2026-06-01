using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace AI3DMeshGen.Models;

/// <summary>
/// Response from GET /api/search-image-urls — a list of full-resolution CDN
/// URLs.  The client fetches each image on demand via /api/proxy-image rather
/// than downloading all of them upfront.
/// </summary>
public class SearchImageUrlsResponse
{
    [JsonPropertyName("urls")]
    public List<string> Urls { get; set; } = new();
}

/// <summary>Single image result from a DuckDuckGo search.</summary>
public class ImageSearchResult
{
    public string ThumbnailUrl  { get; set; } = "";
    /// <summary>Base64-encoded thumbnail pre-fetched by the backend.</summary>
    public string ThumbnailB64  { get; set; } = "";
    public string ThumbnailMime { get; set; } = "";
    /// <summary>Full-resolution URL — used by /api/proxy-image to download the image.</summary>
    public string ContentUrl    { get; set; } = "";
    public string Title         { get; set; } = "";
    public int    Width         { get; set; }
    public int    Height        { get; set; }
}

public class ImageSearchResponse
{
    public List<ImageSearchResult> Results { get; set; } = new();
}
