using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Threading.Tasks;
using AI3DMeshGen.Models;

namespace AI3DMeshGen.Services;

/// <summary>
/// Thin async HTTP client that talks to the Python FastAPI backend on port 8765.
/// A single static HttpClient is shared across all calls — the recommended
/// pattern for HttpClient to avoid socket exhaustion.
/// </summary>
public class BackendService
{
    // 15-minute timeout covers worst-case TripoSG first-run model download +
    // inference time even on slower hardware.
    private static readonly HttpClient _http = new()
    {
        BaseAddress = new Uri("http://127.0.0.1:8765"),
        Timeout      = TimeSpan.FromMinutes(15),
    };

    // ── Health ────────────────────────────────────────────────────────────────

    public async Task<bool> IsHealthyAsync()
    {
        try
        {
            var r = await _http.GetAsync("/health");
            return r.IsSuccessStatusCode;
        }
        catch { return false; }
    }

    // ── Generation ────────────────────────────────────────────────────────────

    /// <summary>
    /// Start a text-to-3D job and return its job ID.
    /// The caller should then poll <see cref="GetJobStatusAsync"/> until complete.
    /// </summary>
    public async Task<string> GenerateMeshAsync(
        string prompt, string quality, int gpuIndex,
        int? steps = null, double? guidanceScale = null)
    {
        var body = new
        {
            prompt,
            quality,
            gpu_index      = gpuIndex,
            steps          = steps.HasValue ? (object?)steps.Value : null,
            guidance_scale = guidanceScale.HasValue ? (object?)guidanceScale.Value : null,
        };
        var resp = await _http.PostAsJsonAsync("/api/generate", body);
        resp.EnsureSuccessStatusCode();
        var result = await resp.Content.ReadFromJsonAsync<GenerateResponse>();
        return result?.JobId ?? throw new Exception("No job_id returned.");
    }

    /// <summary>
    /// Upload a local image file and start an image-to-3D job.
    /// The image is sent as multipart/form-data; the backend runs rembg then TripoSG.
    /// </summary>
    public async Task<string> GenerateMeshFromImageAsync(string imagePath, string quality, int gpuIndex)
    {
        using var form        = new MultipartFormDataContent();
        using var fileStream  = File.OpenRead(imagePath);
        var imageContent      = new StreamContent(fileStream);
        string ext            = Path.GetExtension(imagePath).TrimStart('.').ToLower();
        imageContent.Headers.ContentType =
            new System.Net.Http.Headers.MediaTypeHeaderValue($"image/{(ext == "jpg" ? "jpeg" : ext)}");
        form.Add(imageContent, "image", Path.GetFileName(imagePath));
        form.Add(new StringContent(quality),              "quality");
        form.Add(new StringContent(gpuIndex.ToString()),  "gpu_index");

        var resp = await _http.PostAsync("/api/generate-from-image", form);
        resp.EnsureSuccessStatusCode();
        var result = await resp.Content.ReadFromJsonAsync<GenerateResponse>();
        return result?.JobId ?? throw new Exception("No job_id returned.");
    }

    /// <summary>
    /// Search DuckDuckGo for images and return a list of full-resolution URLs.
    /// Images are NOT downloaded — use <see cref="FetchProxiedImageAsync"/> to get bytes.
    /// </summary>
    public async Task<List<string>> SearchImageUrlsAsync(string query, int count = 6)
    {
        var resp = await _http.GetFromJsonAsync<SearchImageUrlsResponse>(
            $"/api/search-image-urls?q={Uri.EscapeDataString(query)}&count={count}");
        return resp?.Urls ?? new List<string>();
    }

    /// <summary>
    /// Download an image via the backend proxy, which converts it to JPEG.
    /// Proxying is required because WPF can't decode AVIF/WebP CDN responses
    /// and direct CDN requests are often blocked without browser-like headers.
    /// </summary>
    public async Task<byte[]> FetchProxiedImageAsync(string imageUrl)
    {
        var resp = await _http.GetAsync(
            $"/api/proxy-image?url={Uri.EscapeDataString(imageUrl)}");
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadAsByteArrayAsync();
    }

    public async Task<byte[]> SearchFirstImageAsync(string query)
    {
        var resp = await _http.GetAsync(
            $"/api/search-first-image?q={Uri.EscapeDataString(query)}");
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadAsByteArrayAsync();
    }

    public async Task<string> GenerateFromUrlAsync(string imageUrl, string quality, int gpuIndex)
    {
        using var form = new MultipartFormDataContent();
        form.Add(new StringContent(imageUrl),              "image_url");
        form.Add(new StringContent(quality),               "quality");
        form.Add(new StringContent(gpuIndex.ToString()),   "gpu_index");

        var resp = await _http.PostAsync("/api/generate-from-url", form);
        resp.EnsureSuccessStatusCode();
        var result = await resp.Content.ReadFromJsonAsync<GenerateResponse>();
        return result?.JobId ?? throw new Exception("No job_id returned.");
    }

    public async Task CancelJobAsync(string jobId)
    {
        await _http.PostAsync($"/api/cancel/{jobId}", null);
    }

    public async Task<JobStatus> GetJobStatusAsync(string jobId)
    {
        return await _http.GetFromJsonAsync<JobStatus>($"/api/status/{jobId}")
               ?? new JobStatus { Status = "error" };
    }

    public async Task<byte[]> GetMeshDataAsync(string jobId)
        => await _http.GetByteArrayAsync($"/api/mesh/{jobId}");

    // ── GPU ───────────────────────────────────────────────────────────────────

    public async Task<List<GpuInfo>> GetGpuListAsync()
        => await _http.GetFromJsonAsync<List<GpuInfo>>("/api/gpu/list") ?? new();

    public async Task<GpuStatsResponse> GetGpuStatsAsync()
        => await _http.GetFromJsonAsync<GpuStatsResponse>("/api/gpu/stats")
           ?? new GpuStatsResponse { Available = false };

// ── Export ────────────────────────────────────────────────────────────────

    public async Task<byte[]> ExportMeshAsync(string jobId, string format)
        => await _http.GetByteArrayAsync($"/api/export/{jobId}?format={format}");

    // ── Shutdown ──────────────────────────────────────────────────────────────

    /// <summary>
    /// Ask the backend to delete its temp output directories and exit.
    /// Called from MainWindow.OnClosing — fires and forgets with a 3-second cap
    /// so the app doesn't hang if the backend is already dead.
    /// </summary>
    public async Task ShutdownAsync()
    {
        try
        {
            using var cts = new System.Threading.CancellationTokenSource(TimeSpan.FromSeconds(3));
            await _http.PostAsync("/api/shutdown", null, cts.Token);
        }
        catch { /* Backend already dead or unreachable — ignore */ }
    }
}
