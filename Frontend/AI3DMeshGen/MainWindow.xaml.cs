using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Media.Media3D;
using System.Windows.Threading;
using AI3DMeshGen.Models;
using AI3DMeshGen.Services;
using HelixToolkit.Wpf;
using Microsoft.Win32;

namespace AI3DMeshGen;

public partial class MainWindow : Window
{
    // ── Services & state ──────────────────────────────────────────────────────
    private readonly BackendService _backend = new();
    private Process? _backendProcess;
    private static readonly System.Net.Http.HttpClient _imageHttp = new()
    {
        DefaultRequestHeaders = { { "User-Agent", "Mozilla/5.0" } },
        Timeout = TimeSpan.FromSeconds(15),
    };

    private DispatcherTimer? _gpuTimer;
    private DispatcherTimer? _jobTimer;

    private string?       _activeJobId;
    private string?       _meshJobId;          // job with a completed mesh
    private List<GpuInfo> _gpus = new();
    private int           _selectedGpuIndex;
    private string?       _uploadedImagePath;
    private string?       _searchTempPath;   // search-downloaded temp file to delete on clear
    private List<string>  _searchUrls    = new();
    private int           _searchUrlIndex = 0;
    private bool          _isImageUpload;

    // Brush constants for status dot
    private static readonly SolidColorBrush DotGreen  = new(Color.FromRgb(0x00, 0xE6, 0x76));
    private static readonly SolidColorBrush DotOrange = new(Color.FromRgb(0xFF, 0xB3, 0x00));
    private static readonly SolidColorBrush DotRed    = new(Color.FromRgb(0xFF, 0x44, 0x44));
    private static readonly SolidColorBrush DotGray   = new(Color.FromRgb(0x3A, 0x4A, 0x5A));

// ── Maximize respects taskbar (WM_GETMINMAXINFO) ─────────────────────────

    [StructLayout(LayoutKind.Sequential)] private struct POINT  { public int x, y; }
    [StructLayout(LayoutKind.Sequential)] private struct RECT   { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] private struct MINMAXINFO
    {
        public POINT ptReserved, ptMaxSize, ptMaxPosition, ptMinTrackSize, ptMaxTrackSize;
    }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private class MONITORINFO
    {
        public int  cbSize = Marshal.SizeOf(typeof(MONITORINFO));
        public RECT rcMonitor, rcWork;
        public uint dwFlags;
    }

    [DllImport("user32")] private static extern bool  GetMonitorInfo(IntPtr hMonitor, MONITORINFO lpmi);
    [DllImport("user32")] private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint flags);

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        ((HwndSource)PresentationSource.FromVisual(this)).AddHook(WndProc);
    }

    private static IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == 0x0024) // WM_GETMINMAXINFO
        {
            var mmi = Marshal.PtrToStructure<MINMAXINFO>(lParam);
            var monitor = MonitorFromWindow(hwnd, 0x00000002); // MONITOR_DEFAULTTONEAREST
            if (monitor != IntPtr.Zero)
            {
                var mi = new MONITORINFO();
                GetMonitorInfo(monitor, mi);
                mmi.ptMaxPosition.x = Math.Abs(mi.rcWork.Left   - mi.rcMonitor.Left);
                mmi.ptMaxPosition.y = Math.Abs(mi.rcWork.Top    - mi.rcMonitor.Top);
                mmi.ptMaxSize.x     = Math.Abs(mi.rcWork.Right  - mi.rcWork.Left);
                mmi.ptMaxSize.y     = Math.Abs(mi.rcWork.Bottom - mi.rcWork.Top);
                mmi.ptMinTrackSize.x = 1080;
                mmi.ptMinTrackSize.y = 600;
            }
            Marshal.StructureToPtr(mmi, lParam, true);
            handled = true;
        }
        return IntPtr.Zero;
    }

    // ── Title bar ────────────────────────────────────────────────────────────

    private void TitleBar_MouseLeftButtonDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        if (e.ClickCount == 2)
            ToggleMaximize();
        else
            DragMove();
    }

    private void MinimizeButton_Click(object sender, RoutedEventArgs e)
        => WindowState = WindowState.Minimized;

    private void MaximizeButton_Click(object sender, RoutedEventArgs e)
        => ToggleMaximize();

    private void CloseButton_Click(object sender, RoutedEventArgs e)
        => Close();

    protected override void OnClosing(System.ComponentModel.CancelEventArgs e)
    {
        base.OnClosing(e);

        _gpuTimer?.Stop();
        _jobTimer?.Stop();

        if (_searchTempPath != null && File.Exists(_searchTempPath))
            try { File.Delete(_searchTempPath); } catch { }

        // Graceful shutdown — run on thread-pool to avoid UI-thread deadlock
        Task.Run(_backend.ShutdownAsync).Wait(TimeSpan.FromSeconds(2));

        // Hard kill if the process didn't exit on its own
        if (_backendProcess is { HasExited: false })
        {
            try { _backendProcess.Kill(entireProcessTree: true); } catch { }
        }
        _backendProcess?.Dispose();
    }

    private void ToggleMaximize()
        => WindowState = WindowState == WindowState.Maximized
            ? WindowState.Normal
            : WindowState.Maximized;

    // ── Backend auto-launch ───────────────────────────────────────────────────

    // AppContext.BaseDirectory is always the bin output folder (5 levels inside the repo root)
    private static string ProjectRoot =>
        Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));

    private void LaunchBackend()
    {
        string root        = ProjectRoot;
        string backendDir  = Path.Combine(root, "Backend");
        string backendMain = Path.Combine(backendDir, "main.py");
        if (!File.Exists(backendMain)) return;

        string venvPython = Path.Combine(root, ".venv", "Scripts", "python.exe");
        string python     = File.Exists(venvPython) ? venvPython : "python";

        var psi = new ProcessStartInfo
        {
            FileName         = python,
            Arguments        = $"\"{backendMain}\"",
            WorkingDirectory = backendDir,
            UseShellExecute  = false,
            CreateNoWindow   = true,
        };

        try { _backendProcess = Process.Start(psi); }
        catch { /* surfaces as "failed to start" status */ }
    }

    private async Task EnsureBackendRunningAsync()
    {
        if (await _backend.IsHealthyAsync()) return;   // already up (start.bat was used)

        LaunchBackend();

        for (int i = 0; i < 30; i++)                   // wait up to 30 s
        {
            await Task.Delay(1000);
            if (await _backend.IsHealthyAsync()) return;
        }
    }

    // ── Init ──────────────────────────────────────────────────────────────────

    public MainWindow()
    {
        InitializeComponent();
        Loaded       += MainWindow_Loaded;
        StateChanged += (_, _) =>
            MaxRestoreButton.Content = WindowState == WindowState.Maximized ? "❐" : "□";
    }

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        SetStatus("Starting backend…", DotOrange);

        await EnsureBackendRunningAsync();

        bool ok = await _backend.IsHealthyAsync();
        if (!ok)
        {
            SetStatus("Backend failed to start — run setup.bat first", DotRed);
            GenerateButton2.IsEnabled = false;
            return;
        }

        await LoadGpuListAsync();
        StartGpuPolling();
        SetStatus("Ready  ·  No active task", DotGreen);
    }

    // ── GPU list ──────────────────────────────────────────────────────────────

    private async Task LoadGpuListAsync()
    {
        SetGpuStatus("Scanning devices…", DotOrange);
        GpuNameLabel.Text = "Scanning…";
        GpuSubLabel.Text  = "";
        RescanGpuButton.IsEnabled = false;

        try
        {
            _gpus = await _backend.GetGpuListAsync();

            var primary = _gpus.FirstOrDefault(g => g.Available) ?? _gpus[0];
            _selectedGpuIndex = primary.Index;
            UpdateGpuCard(primary);

            if (primary.Available)
                SetGpuStatus("CUDA Ready", new SolidColorBrush(Color.FromRgb(0x00, 0xE6, 0x76)));
            else
                SetGpuStatus("No CUDA Cores", DotRed);
        }
        catch
        {
            SetGpuStatus("Scan failed", DotRed);
            GpuNameLabel.Text = "No GPU detected";
            GpuSubLabel.Text  = "Check backend connection";
        }
        finally
        {
            RescanGpuButton.IsEnabled = true;
        }
    }

    private void SetGpuStatus(string text, SolidColorBrush brush)
    {
        GpuStatusLabel.Text       = text;
        GpuStatusLabel.Foreground = brush;
        GpuStatusDot.Fill         = brush;
    }

    private void UpdateGpuCard(GpuInfo g)
    {
        GpuNameLabel.Text        = g.Name;
        GpuSubLabel.Text         = g.Available
            ? $"{g.Arch}  ·  {g.VramGb:F1} GB VRAM"
            : "No CUDA Cores detected";
        GpuArchLabel.Text        = g.Available ? g.Arch : "—";
        GpuVramLabel.Text        = g.Available ? $"{g.VramGb:F1} GB" : "—";
        GpuCudaCoresLabel.Text   = g.Available && g.CudaCores > 0
            ? $"{g.CudaCores:N0}"
            : "—";
    }

    private async void RescanGpuButton_Click(object sender, RoutedEventArgs e)
    {
        await LoadGpuListAsync();
    }

    // ── GPU polling ───────────────────────────────────────────────────────────

    private void StartGpuPolling()
    {
        _gpuTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(1500) };
        _gpuTimer.Tick += async (_, _) => await PollGpuStatsAsync();
        _gpuTimer.Start();
    }

    private async Task PollGpuStatsAsync()
    {
        try
        {
            var stats = await _backend.GetGpuStatsAsync();
            if (!stats.Available || stats.Gpus.Count == 0) return;

            var s = stats.Gpus.FirstOrDefault(g => g.Index == _selectedGpuIndex)
                    ?? stats.Gpus[0];

            CoreUtilLabel.Text = $"{s.UtilPercent:F0}%";
            VramLabel.Text     = $"{s.VramUsedPercent:F0}%";
            TempLabel.Text     = s.TempC  > 0 ? $"{s.TempC:F0}°C"  : "—°C";
            PowerLabel.Text    = s.PowerW > 0 ? $"{s.PowerW:F0}W"  : "—W";
            VramConsumedLabel.Text = s.VramTotalGb > 0
                ? $"{s.VramUsedGb:F1}/{s.VramTotalGb:F1} GB"
                : "—/— GB";

            GpuGraph.AddDataPoint(s.UtilPercent, s.VramUsedPercent);
        }
        catch { /* swallow; backend may be briefly busy */ }
    }

    // ── Image upload ──────────────────────────────────────────────────────────

    private void BrowseImageButton_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title  = "Select Reference Image",
            Filter = "Image files|*.jpg;*.jpeg;*.png;*.bmp;*.webp|All files|*.*",
        };
        if (dlg.ShowDialog() != true) return;
        SetUploadedImage(dlg.FileName);
    }

    private void DropZone_DragOver(object sender, DragEventArgs e)
    {
        if (e.Data.GetDataPresent(DataFormats.FileDrop))
        {
            e.Effects = DragDropEffects.Copy;
            DropZoneBorder.BorderBrush = (SolidColorBrush)FindResource("AccentCyanBrush");
        }
        else
        {
            e.Effects = DragDropEffects.None;
        }
        e.Handled = true;
    }

    private void DropZone_DragLeave(object sender, DragEventArgs e)
    {
        DropZoneBorder.BorderBrush = (SolidColorBrush)FindResource("BorderBrush");
    }

    private void DropZone_Drop(object sender, DragEventArgs e)
    {
        DropZoneBorder.BorderBrush = (SolidColorBrush)FindResource("BorderBrush");
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;

        var files  = (string[])e.Data.GetData(DataFormats.FileDrop);
        var images = files?.Where(f =>
        {
            string ext = Path.GetExtension(f).ToLowerInvariant();
            return ext is ".jpg" or ".jpeg" or ".png" or ".bmp" or ".webp";
        }).ToList();

        if (images is null || images.Count == 0) return;

        SetUploadedImage(images[0]);
    }

    private void ClearImageButton_Click(object sender, RoutedEventArgs e)
        => ClearUploadedImage();

    private void PreviewImageButton_Click(object sender, RoutedEventArgs e)
    {
        if (_uploadedImagePath is null) return;
        new ImagePreviewWindow(_uploadedImagePath) { Owner = this }.Show();
    }

    private void ClearViewportButton_Click(object sender, RoutedEventArgs e)
    {
        Viewport3D.Children.Clear();
        Viewport3D.Visibility        = Visibility.Collapsed;
        EmptyState.Visibility        = Visibility.Visible;
        ClearViewportButton.Visibility = Visibility.Collapsed;
        SetExportEnabled(false);
        _activeJobId = null;
        _meshJobId   = null;
        SetStatus("Ready  ·  No active task", DotGreen);
    }

    private void SetUploadedImage(string path)
    {
        // If replacing a search temp with a user file, delete the old temp
        if (_searchTempPath is not null && _searchTempPath != path)
        {
            try { File.Delete(_searchTempPath); } catch { }
            _searchTempPath = null;
        }
        _uploadedImagePath = path;
        var bmp = new BitmapImage(new Uri(path));
        UploadedImagePreview.Source    = bmp;
        DropZoneEmpty.Visibility       = Visibility.Collapsed;
        DropZonePreview.Visibility     = Visibility.Visible;
        PreviewImageButton.IsEnabled   = true;
    }

    private void ClearUploadedImage()
    {
        // Delete the temp file created by Search (not user-browsed files)
        if (_searchTempPath is not null)
        {
            try { File.Delete(_searchTempPath); } catch { }
            _searchTempPath = null;
        }
        _uploadedImagePath           = null;
        UploadedImagePreview.Source  = null;
        DropZoneEmpty.Visibility     = Visibility.Visible;
        DropZonePreview.Visibility   = Visibility.Collapsed;
        PreviewImageButton.IsEnabled = false;
    }

    // ── Generation ────────────────────────────────────────────────────────────

    private async void GenerateButton_Click(object sender, RoutedEventArgs e)
    {
        string prompt  = PromptTextBox.Text.Trim();
        bool hasImage  = _uploadedImagePath is not null;
        bool hasPrompt = !string.IsNullOrWhiteSpace(prompt);

        if (!hasImage && !hasPrompt)
        {
            PromptTextBox.Focus();
            return;
        }

        string quality  = GetSelectedQuality();
        _isImageUpload  = hasImage;

        SetGeneratingUI(true);
        SetStatus("Generating mesh…", DotOrange);

        try
        {
            _activeJobId = hasImage
                ? await _backend.GenerateMeshFromImageAsync(_uploadedImagePath!, quality, _selectedGpuIndex)
                : await _backend.GenerateMeshAsync(prompt, quality, _selectedGpuIndex);
            StartJobPolling();
        }
        catch (Exception ex)
        {
            SetGeneratingUI(false);
            SetStatus($"Error: {ex.Message}", DotRed);
        }
    }

    private void StartJobPolling()
    {
        _jobTimer?.Stop();
        _jobTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _jobTimer.Tick += async (_, _) => await PollJobStatusAsync();
        _jobTimer.Start();
    }

    private async Task PollJobStatusAsync()
    {
        if (_activeJobId is null) return;

        try
        {
            var job = await _backend.GetJobStatusAsync(_activeJobId);

            // Update progress bar
            GenProgress.Value    = job.Progress;
            GenPercentLabel.Text = $"{job.Progress} %";

            switch (job.Status)
            {
                case "queued":
                    ProgressStatusText.Text = "Queued…";
                    break;
                case "generating":
                    ProgressStatusText.Text = _isImageUpload
                        ? job.Progress < 20
                            ? "Removing background…"
                            : job.Progress < 55
                                ? "Generating multi-view images…"
                                : job.Progress < 75
                                    ? "Loading reconstruction model…"
                                    : job.Progress < 95
                                        ? "Reconstructing 3D mesh…"
                                        : "Finalizing mesh…"
                        : job.Progress < 10
                            ? "Preparing…"
                            : job.Progress < 38
                                ? "Generating reference image…"
                                : job.Progress < 48
                                    ? "Loading TripoSG model…"
                                    : job.Progress < 93
                                        ? "Generating 3D mesh…"
                                        : "Finalizing mesh…";
                    break;
                case "complete":
                    _jobTimer?.Stop();
                    await OnMeshReadyAsync(job);
                    break;
                case "error":
                    _jobTimer?.Stop();
                    SetGeneratingUI(false);
                    SetStatus($"Generation failed: {job.Error}", DotRed);
                    break;
            }
        }
        catch { /* retry next tick */ }
    }

    private async Task OnMeshReadyAsync(JobStatus job)
    {
        _meshJobId = job.JobId;

        try
        {
            ProgressStatusText.Text = "Loading mesh…";
            byte[] data = await _backend.GetMeshDataAsync(job.JobId);

            // Save to temp file and load into HelixViewport3D
            string tmpPath = Path.Combine(Path.GetTempPath(), $"ai3dmesh_{job.JobId}.obj");
            await File.WriteAllBytesAsync(tmpPath, data);
            await LoadMeshIntoViewportAsync(tmpPath);

            SetGeneratingUI(false);
            SetExportEnabled(true);
            EmptyState.Visibility = Visibility.Collapsed;
            SetStatus("Mesh ready  ·  Orbit with left-drag  ·  Scroll to zoom", DotGreen);
        }
        catch (Exception ex)
        {
            SetGeneratingUI(false);
            SetStatus($"Mesh load error: {ex.Message}", DotRed);
        }
    }

    private async Task LoadMeshIntoViewportAsync(string objPath)
    {
        // Parse the OBJ on a background thread so the UI stays responsive,
        // then freeze the model so it can cross thread boundaries into WPF.
        var model = await Task.Run(() =>
        {
            var reader = new ObjReader();
            var m = reader.Read(objPath);
            m?.Freeze();
            return m;
        });

        Viewport3D.Children.Clear();
        Viewport3D.Children.Add(new DefaultLights());

        if (model is not null)
        {
            Viewport3D.Children.Add(new ModelVisual3D { Content = model });
            Viewport3D.ZoomExtents(300);
        }

        Viewport3D.Visibility = Visibility.Visible;
        EmptyState.Visibility = Visibility.Collapsed;
        ClearViewportButton.Visibility = Visibility.Visible;
    }

    // ── Export ────────────────────────────────────────────────────────────────

    private async void ExportButton_Click(object sender, RoutedEventArgs e)
    {
        if (_meshJobId is null || sender is not Button btn) return;

        string fmt = btn.Tag?.ToString() ?? "obj";

        var dlg = new SaveFileDialog
        {
            FileName   = "mesh",
            DefaultExt = $".{fmt}",
            Filter     = fmt.ToUpper() switch
            {
                "OBJ"  => "Wavefront OBJ|*.obj",
                "FBX"  => "Autodesk FBX|*.fbx",
                "GLB"  => "glTF Binary|*.glb",
                "USD"  => "Universal Scene Description|*.usd",
                _      => "All files|*.*",
            },
        };

        if (dlg.ShowDialog() != true) return;

        SetStatus($"Exporting .{fmt.ToUpper()}…", DotOrange);
        try
        {
            byte[] data = await _backend.ExportMeshAsync(_meshJobId, fmt);
            await File.WriteAllBytesAsync(dlg.FileName, data);
            SetStatus($"Exported → {dlg.FileName}", DotGreen);
        }
        catch (Exception ex)
        {
            SetStatus($"Export failed: {ex.Message}", DotRed);
        }
    }

    // ── UI helpers ────────────────────────────────────────────────────────────

    private void SetGeneratingUI(bool generating)
    {
        GenerateButton2.Visibility = generating ? Visibility.Collapsed : Visibility.Visible;
        StopButton.Visibility      = generating ? Visibility.Visible   : Visibility.Collapsed;
        ProgressOverlay.Visibility = generating ? Visibility.Visible   : Visibility.Collapsed;

        if (!generating)
        {
            GenProgress.Value    = 0;
            GenPercentLabel.Text = "0 %";
        }
    }

    private async void StopButton_Click(object sender, RoutedEventArgs e)
    {
        StopButton.IsEnabled = false;
        string? jobId = _activeJobId;
        _jobTimer?.Stop();
        _activeJobId = null;

        if (jobId is not null)
        {
            try { await _backend.CancelJobAsync(jobId); } catch { }
        }

        SetGeneratingUI(false);
        SetStatus("Generation cancelled", DotGray);
        StopButton.IsEnabled = true;
    }

    private void SetStatus(string text, SolidColorBrush dotBrush)
    {
        StatusLabel.Text  = text;
        StatusDot.Fill    = dotBrush;
    }

    private void SetExportEnabled(bool enabled)
    {
        ExportObj.IsEnabled = enabled;
        ExportStatusLabel.Text = enabled ? "Ready" : "No mesh";
        ExportStatusLabel.Foreground = enabled
            ? new SolidColorBrush(Color.FromRgb(0x00, 0xE6, 0x76))
            : (SolidColorBrush)FindResource("TextMutedBrush");
    }

    private string GetSelectedQuality() => "final";

    // ── Prompt text box ───────────────────────────────────────────────────────

    private void PromptTextBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        int len = PromptTextBox.Text.Length;
        CharCountLabel.Text           = $"{len} / 500";
        PromptPlaceholder.Visibility  = len == 0 ? Visibility.Visible : Visibility.Collapsed;
        SearchImagesButton.IsEnabled  = len > 0;
    }

    // ── Image search + re-roll ────────────────────────────────────────────────

    private async void SearchImagesButton_Click(object sender, RoutedEventArgs e)
    {
        string query = PromptTextBox.Text.Trim();
        if (string.IsNullOrEmpty(query)) return;

        SearchImagesButton.IsEnabled = false;
        ReRollButton.IsEnabled       = false;
        SetStatus("Searching for reference images…", DotOrange);

        try
        {
            _searchUrls     = await _backend.SearchImageUrlsAsync(query, 6);
            _searchUrlIndex = 0;

            if (_searchUrls.Count == 0)
            {
                SetStatus("No images found — try a different query", DotRed);
                return;
            }

            await ApplySearchUrlAsync(_searchUrls[0]);
            ReRollButton.IsEnabled = _searchUrls.Count > 1;
        }
        catch (Exception ex)
        {
            ClearUploadedImage();
            _searchUrls.Clear();
            SetStatus($"Search failed: {ex.Message}", DotRed);
        }
        finally
        {
            SearchImagesButton.IsEnabled = !string.IsNullOrWhiteSpace(PromptTextBox.Text);
        }
    }

    private async void ReRollButton_Click(object sender, RoutedEventArgs e)
    {
        if (_searchUrls.Count == 0) return;

        ReRollButton.IsEnabled = false;
        _searchUrlIndex        = (_searchUrlIndex + 1) % _searchUrls.Count;

        try
        {
            await ApplySearchUrlAsync(_searchUrls[_searchUrlIndex]);
        }
        catch (Exception ex)
        {
            SetStatus($"Re-roll failed: {ex.Message}", DotRed);
        }
        finally
        {
            ReRollButton.IsEnabled = _searchUrls.Count > 1;
        }
    }

    private async Task ApplySearchUrlAsync(string contentUrl)
    {
        SetStatus($"Fetching image {_searchUrlIndex + 1} / {_searchUrls.Count}…", DotOrange);
        var bytes = await _backend.FetchProxiedImageAsync(contentUrl);
        string path = Path.Combine(Path.GetTempPath(), $"search_{Guid.NewGuid()}.jpg");
        await File.WriteAllBytesAsync(path, bytes);
        SetUploadedImage(path);
        _searchTempPath = path;
        SetStatus($"Image {_searchUrlIndex + 1} / {_searchUrls.Count}  ·  Click Generate or ↻ to re-roll", DotGreen);
    }

}
