using System.Text.Json.Serialization;

namespace AI3DMeshGen.Models;

/// <summary>
/// Snapshot of a backend generation job, returned by GET /api/status/{job_id}.
/// The frontend polls this every second while a job is running.
/// </summary>
public class JobStatus
{
    [JsonPropertyName("job_id")]    public string  JobId    { get; set; } = "";
    /// <summary>One of: queued | generating | complete | cancelled | error</summary>
    [JsonPropertyName("status")]    public string  Status   { get; set; } = "";
    /// <summary>0–100 progress percentage driven by TripoSG diffusion steps.</summary>
    [JsonPropertyName("progress")]  public int     Progress { get; set; }
    [JsonPropertyName("mesh_path")] public string? MeshPath { get; set; }
    [JsonPropertyName("error")]     public string? Error    { get; set; }
}

/// <summary>
/// Response body from POST /api/generate — contains the job ID used for all
/// subsequent status polls and mesh download calls.
/// </summary>
public class GenerateResponse
{
    [JsonPropertyName("job_id")] public string JobId { get; set; } = "";
}
