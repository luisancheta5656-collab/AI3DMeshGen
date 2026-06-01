using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace AI3DMeshGen.Models;

/// <summary>Static GPU properties returned once on startup and on Rescan.</summary>
public class GpuInfo
{
    [JsonPropertyName("index")]       public int    Index     { get; set; }
    [JsonPropertyName("name")]        public string Name      { get; set; } = "";
    [JsonPropertyName("vram_gb")]     public double VramGb    { get; set; }
    [JsonPropertyName("arch")]        public string Arch      { get; set; } = "";
    [JsonPropertyName("cuda_cores")]  public int    CudaCores { get; set; }
    /// <summary>False when PyTorch was built without CUDA (CPU-only install).</summary>
    [JsonPropertyName("available")]   public bool   Available { get; set; }
}

/// <summary>Live GPU metrics polled every ~1.5 seconds from /api/gpu/stats.</summary>
public class GpuStat
{
    [JsonPropertyName("index")]              public int    Index           { get; set; }
    [JsonPropertyName("util_percent")]       public double UtilPercent     { get; set; }
    [JsonPropertyName("vram_used_gb")]       public double VramUsedGb      { get; set; }
    [JsonPropertyName("vram_total_gb")]      public double VramTotalGb     { get; set; }
    [JsonPropertyName("vram_used_percent")]  public double VramUsedPercent { get; set; }
    [JsonPropertyName("temp_c")]             public double TempC           { get; set; }
    [JsonPropertyName("power_w")]            public double PowerW          { get; set; }
    [JsonPropertyName("fan_percent")]        public double FanPercent      { get; set; }
}

public class GpuStatsResponse
{
    [JsonPropertyName("available")] public bool          Available { get; set; }
    [JsonPropertyName("gpus")]      public List<GpuStat> Gpus      { get; set; } = new();
}
